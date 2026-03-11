"""
voice_io.py — Cognitive Companion
Interface vocale naturelle et à faible latence :
  - STT : faster-whisper + VAD intelligent (arrêt automatique au silence)
  - TTS : piper-tts avec streaming phrase par phrase (1ère syllabe rapide)
  - Interruption : détection microphone pendant que l'agent parle

Architecture :
  - Pas de fenêtre fixe de 5s : enregistrement démarre à la parole, s'arrête au silence
  - Streaming : chaque phrase est synthétisée et jouée dès qu'elle est prête
  - Si le patient parle pendant la réponse → l'agent s'arrête et réécoute
"""

import os
import io
import re
import wave
import time
import tempfile
import threading
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.console import Console

console = Console()

# ============================================================
# Paramètres VAD (Voice Activity Detection)
# Ajustez VAD_ENERGY_THRESHOLD selon votre microphone
# Valeur typique : 0.01 (microphone sensible) à 0.05 (environnement bruyant)
# ============================================================
SAMPLE_RATE = 16000           # Hz — whisper attend du 16kHz
CHUNK_DURATION = 0.05         # 50ms par chunk de capture
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

VAD_ENERGY_THRESHOLD = 0.015  # RMS seuil détection parole (à ajuster)
VAD_SILENCE_DURATION = 1.3    # secondes de silence pour arrêter l'enregistrement
VAD_MAX_DURATION = 12.0       # durée max d'enregistrement (sécurité)
VAD_MIN_SPEECH_CHUNKS = 4     # chunks min de parole avant de commencer à sauvegarder
VAD_WAIT_TIMEOUT = 25.0       # secondes max d'attente avant détection parole

INTERRUPT_THRESHOLD = 0.08   # RMS seuil pour interrompre la réponse TTS
INTERRUPT_GRACE_S = 1.0       # secondes de grâce au début de la synthèse


# ============================================================
# STT — Speech-to-Text avec VAD intelligent
# ============================================================

class SpeechToText:
    """
    Moteur STT local basé sur faster-whisper.
    Utilise VAD énergie-RMS pour démarrer/arrêter l'enregistrement
    automatiquement, sans fenêtre de temps fixe.
    """

    def __init__(self, model_size: str = "tiny", language: str = "fr"):
        self.model_size = model_size
        self.language = language
        self._model = None
        self._load_thread = None
        console.print(f"[dim]STT: Chargement Whisper '{model_size}' en cours...[/dim]")
        self._load_model_async()

    def _load_model_async(self):
        """Charge le modèle Whisper dans un thread de fond."""
        def _load():
            try:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8"
                )
                console.print(f"[green]✓ STT Whisper '{self.model_size}' prêt[/green]")
            except ImportError:
                console.print("[yellow]⚠ faster-whisper non installé.[/yellow]")
            except Exception as e:
                console.print(f"[red]Erreur chargement Whisper: {e}[/red]")

        self._load_thread = threading.Thread(target=_load, daemon=True)
        self._load_thread.start()

    def _ensure_loaded(self):
        if self._load_thread and self._load_thread.is_alive():
            console.print("[dim]Chargement STT en cours...[/dim]")
            self._load_thread.join(timeout=60)

    def _transcribe_array(self, audio: np.ndarray) -> str:
        """Transcrit un array numpy float32 en texte."""
        self._ensure_loaded()
        if self._model is None:
            return ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            sf.write(tmp_path, audio, SAMPLE_RATE)
            segments, _ = self._model.transcribe(
                tmp_path,
                beam_size=3,
                language=self.language,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=300)
            )
            text = " ".join(seg.text.strip() for seg in segments)
            os.unlink(tmp_path)
            return text.strip()
        except Exception as e:
            console.print(f"[red]Erreur transcription: {e}[/red]")
            return ""

    def listen_smart(
        self,
        stop_event: Optional[threading.Event] = None
    ) -> str:
        """
        Écoute intelligente avec VAD RMS :
        1. Attend le début de la parole (max VAD_WAIT_TIMEOUT s)
        2. Enregistre tant que la parole continue
        3. Arrête automatiquement après VAD_SILENCE_DURATION de silence
        4. S'arrête si stop_event est signalé (interruption externe)

        Returns: texte transcrit, ou "" si aucune parole détectée
        """
        self._ensure_loaded()

        console.print("[bold cyan]🎤 En écoute... (parlez librement)[/bold cyan]")

        chunks: list[np.ndarray] = []
        speech_started = False
        speech_chunk_count = 0
        silence_chunk_count = 0
        total_record_chunks = 0

        silence_limit = int(VAD_SILENCE_DURATION / CHUNK_DURATION)
        max_record_chunks = int(VAD_MAX_DURATION / CHUNK_DURATION)
        wait_limit = int(VAD_WAIT_TIMEOUT / CHUNK_DURATION)

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=CHUNK_SIZE
            ) as stream:

                # ── Phase 1 : attendre le début de la parole ──────────────
                for _ in range(wait_limit):
                    if stop_event and stop_event.is_set():
                        return ""
                    data, _ = stream.read(CHUNK_SIZE)
                    energy = float(np.sqrt(np.mean(data ** 2)))
                    if energy > VAD_ENERGY_THRESHOLD:
                        speech_started = True
                        console.print(
                            "[bold yellow]🎤 Parole détectée — enregistrement...[/bold yellow]"
                        )
                        chunks.append(data.copy())
                        speech_chunk_count = 1
                        break

                if not speech_started:
                    return ""

                # ── Phase 2 : enregistrer jusqu'au silence ─────────────────
                while total_record_chunks < max_record_chunks:
                    if stop_event and stop_event.is_set():
                        break
                    data, _ = stream.read(CHUNK_SIZE)
                    energy = float(np.sqrt(np.mean(data ** 2)))
                    chunks.append(data.copy())
                    total_record_chunks += 1

                    if energy > VAD_ENERGY_THRESHOLD:
                        speech_chunk_count += 1
                        silence_chunk_count = 0
                    else:
                        silence_chunk_count += 1

                    # Arrêt après silence suffisant (si au moins quelques chunks de parole)
                    if (speech_chunk_count >= VAD_MIN_SPEECH_CHUNKS
                            and silence_chunk_count >= silence_limit):
                        break

        except Exception as e:
            console.print(f"[red]Erreur microphone: {e}[/red]")
            return ""

        if not chunks or speech_chunk_count < VAD_MIN_SPEECH_CHUNKS:
            return ""

        audio = np.concatenate(chunks, axis=0).flatten()
        return self._transcribe_array(audio)

    # Compatibilité ancien code
    def transcribe_from_microphone(self, duration_seconds: int = 5) -> str:
        return self.listen_smart()


# ============================================================
# TTS — Text-to-Speech avec streaming et interruption
# ============================================================

class TextToSpeech:
    """
    Moteur TTS piper-tts avec :
    - Streaming phrase par phrase : première syllabe < 300ms
    - Détection d'interruption via microphone en arrière-plan
    - Fallback automatique si piper non disponible
    """

    def __init__(
        self,
        voice_model_path: str = "./voices/fr_FR-upmc-medium.onnx",
        speed: float = 1.0,
    ):
        self.voice_model_path = str(Path(voice_model_path).resolve())
        self.speed = max(0.5, min(speed, 2.0))
        self._length_scale = round(1.0 / self.speed, 3)

        # Chemin absolu du binaire piper dans le venv courant
        venv_piper = Path(__file__).parent / ".venv" / "bin" / "piper"
        self._piper_bin = str(venv_piper) if venv_piper.exists() else None

        self._voice = None        # PiperVoice Python object
        self._piper_mode = None   # 'python_api' | 'binary' | None
        self._fallback = None     # pyttsx3 engine

        # État de lecture
        self._speaking = False
        self._interrupt = threading.Event()  # signal d'interruption

        self._init_tts()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_tts(self):
        voice_path = Path(self.voice_model_path)
        config_path = Path(self.voice_model_path + ".json")

        if not voice_path.exists():
            console.print(
                f"[yellow]⚠ Modèle voix introuvable: {self.voice_model_path}[/yellow]\n"
                f"[dim]Télécharger: https://github.com/rhasspy/piper/blob/master/VOICES.md[/dim]"
            )
        elif not config_path.exists():
            console.print(f"[yellow]⚠ Config manquante: {config_path}[/yellow]")
        else:
            # Priorité 1 : PiperVoice Python API
            try:
                from piper import PiperVoice
                self._voice = PiperVoice.load(str(voice_path), str(config_path))
                self._piper_mode = "python_api"
                console.print("[green]✓ TTS piper Python API prêt[/green]")
                return
            except Exception as e:
                console.print(f"[dim yellow]Piper Python API: {e}[/dim yellow]")

            # Priorité 2 : binaire piper dans le venv
            if self._piper_bin:
                try:
                    r = subprocess.run(
                        [self._piper_bin, "--version"],
                        capture_output=True, text=True, timeout=5
                    )
                    if r.returncode == 0:
                        self._piper_mode = "binary"
                        console.print("[green]✓ TTS piper binaire prêt[/green]")
                        return
                except Exception as e:
                    console.print(f"[dim yellow]Piper binaire: {e}[/dim yellow]")

        # Priorité 3 : pyttsx3
        self._init_fallback()

    def _init_fallback(self):
        try:
            import pyttsx3
            self._fallback = pyttsx3.init()
            self._fallback.setProperty("rate", 130)
            for v in self._fallback.getProperty("voices"):
                if "fr" in v.id.lower() or "french" in v.name.lower():
                    self._fallback.setProperty("voice", v.id)
                    break
            console.print("[yellow]⚠ TTS: pyttsx3 (voix système)[/yellow]")
        except ImportError:
            console.print("[yellow]⚠ Aucun TTS disponible — mode silencieux[/yellow]")

    # ── API publique ──────────────────────────────────────────────────────────

    def speak(self, text: str, interruptible: bool = True):
        """
        Synthétise et joue le texte en streaming phrase par phrase.
        Si interruptible=True, s'arrête si le patient commence à parler.
        """
        if not text or not text.strip():
            return

        self._interrupt.clear()
        self._speaking = True

        try:
            if self._piper_mode == "python_api":
                self._speak_streaming(text, interruptible)
            elif self._piper_mode == "binary":
                self._speak_binary(text)
            elif self._fallback:
                self._speak_fallback(text)
            else:
                console.print(f"[dim italic]🔇 {text}[/dim italic]")
        finally:
            self._speaking = False

    def stop(self):
        """Force l'arrêt de la lecture en cours."""
        self._interrupt.set()
        sd.stop()

    def was_interrupted(self) -> bool:
        return self._interrupt.is_set()

    # ── Streaming phrase par phrase (piper Python API) ────────────────────────

    def _split_sentences(self, text: str) -> list[str]:
        """Découpe le texte en unités de synthèse naturelles."""
        # Découpe sur ponctuation forte, virgule longue, ou tiret de dialogue
        parts = re.split(r'(?<=[.!?…])\s+|(?<=,)\s+(?=[A-ZÀÂÀÉÈÊËÎÏÔÙÛÜÇ\w]{4,})', text)
        result = []
        buf = ""
        for p in parts:
            p = p.strip()
            if not p:
                continue
            buf = (buf + " " + p).strip() if buf else p
            if len(buf) >= 25 or (buf and buf[-1] in ".!?…"):
                result.append(buf)
                buf = ""
        if buf:
            result.append(buf)
        return result or [text]

    def _synthesize_sentence(self, sentence: str):
        """Synthétise une phrase entière."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self._voice.synthesize(sentence, wf, length_scale=self._length_scale)
        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            audio = audio.reshape(-1, ch)
        return audio, sr

    def _speak_streaming(self, text: str, interruptible: bool):
        """Synthèse et lecture phrase par phrase pour un son fluide."""
        sentences = self._split_sentences(text)

        monitor = None
        if interruptible:
            monitor = threading.Thread(
                target=self._interrupt_monitor,
                daemon=True
            )
            monitor.start()

        try:
            for sentence in sentences:
                if self._interrupt.is_set():
                    break
                if not sentence.strip():
                    continue
                
                try:
                    audio, sr = self._synthesize_sentence(sentence)
                    if not self._interrupt.is_set():
                        sd.play(audio, sr)
                        sd.wait()
                except Exception as e:
                    console.print(f"[dim yellow]Piper synthesis: {e}[/dim yellow]")
        finally:
            self._interrupt.set()  # Arrêter le thread monitor
            if monitor:
                monitor.join(timeout=1.0)

    def _interrupt_monitor(self):
        """
        Surveille le microphone en arrière-plan.
        Si le patient parle pendant la synthèse → déclenche l'interruption.
        """
        try:
            # Grace period : ignorer les premiers millisecondes
            # (évite que le son du haut-parleur déclenche une fausse interruption)
            time.sleep(INTERRUPT_GRACE_S)

            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=CHUNK_SIZE
            ) as stream:
                consecutive = 0
                while not self._interrupt.is_set():
                    data, _ = stream.read(CHUNK_SIZE)
                    energy = float(np.sqrt(np.mean(data ** 2)))
                    if energy > INTERRUPT_THRESHOLD:
                        consecutive += 1
                        if consecutive >= 3:  # 3 chunks × 50ms = 150ms de parole continue
                            console.print(
                                "\n[bold yellow]👂 Interruption détectée...[/bold yellow]"
                            )
                            self._interrupt.set()
                            sd.stop()
                            break
                    else:
                        consecutive = 0
        except Exception:
            pass

    # ── Fallbacks ─────────────────────────────────────────────────────────────

    def _speak_binary(self, text: str):
        """TTS via binaire piper (sans streaming)."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            cmd = [
                self._piper_bin, "--model", self.voice_model_path,
                "--output_file", tmp_path,
                "--length_scale", str(self._length_scale)
            ]
            r = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, timeout=30)
            if r.returncode == 0:
                data, sr = sf.read(tmp_path)
                sd.play(data, sr)
                sd.wait()
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except Exception as e:
            console.print(f"[dim yellow]Piper binary: {e}[/dim yellow]")
            if self._fallback:
                self._speak_fallback(text)

    def _speak_fallback(self, text: str):
        try:
            self._fallback.say(text)
            self._fallback.runAndWait()
        except Exception as e:
            console.print(f"[dim red]TTS fallback: {e}[/dim red]")


# ============================================================
# Interface vocale unifiée
# ============================================================

class VoiceInterface:
    """
    Interface vocale complète : STT + TTS avec gestion des interruptions.
    Conçue pour une interaction naturelle avec des patients Alzheimer.
    """

    def __init__(
        self,
        stt_model: str = "tiny",
        language: str = "fr",
        voice_model_path: str = "./voices/fr_FR-upmc-medium.onnx",
        voice_enabled: bool = True,
    ):
        self.language = language
        self.voice_enabled = voice_enabled
        self._stop_listen = threading.Event()

        self.stt = SpeechToText(model_size=stt_model, language=language)
        self.tts = TextToSpeech(voice_model_path=voice_model_path) if voice_enabled else None

    def listen(self, duration: int = 5) -> str:
        """Écoute intelligente VAD (duration ignoré — arrêt automatique)."""
        self._stop_listen.clear()
        return self.stt.listen_smart(stop_event=self._stop_listen)

    def speak(self, text: str, interruptible: bool = True):
        """Synthèse et lecture streaming avec détection d'interruption."""
        if self.tts and self.voice_enabled:
            self.tts.speak(text, interruptible=interruptible)

    def was_interrupted(self) -> bool:
        """True si la dernière réponse a été interrompue par le patient."""
        return self.tts.was_interrupted() if self.tts else False

    def listen_and_respond(self, response_text: str, listen_duration: int = 5) -> str:
        """Lit la réponse puis écoute (méthode de compatibilité)."""
        self.speak(response_text)
        return self.listen()
