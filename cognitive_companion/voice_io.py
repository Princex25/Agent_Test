"""
voice_io.py — Cognitive Companion
Interface vocale locale :
  - STT : faster-whisper (Speech-to-Text, 100% local, gratuit)
  - TTS : piper-tts (Text-to-Speech voix française, 100% local, gratuit)

Inspiré de : Ref/Communication_Emotionnelle/faster-whisper/
             Ref/Communication_Emotionnelle/WhisperLive/
             Ref/Communication_Emotionnelle/coqui-ai-TTS/
"""

import os
import io
import wave
import tempfile
import threading
import subprocess
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()

# ============================================================
# STT - Speech-to-Text avec faster-whisper (100% local)
# ============================================================

class SpeechToText:
    """
    Moteur STT local basé sur faster-whisper.
    Traitement entièrement en local, aucun envoi de données à l'extérieur.
    Optimisé pour CPU (int8) – fonctionne sans GPU.
    """

    def __init__(self, model_size: str = "small", language: str = "fr"):
        self.model_size = model_size
        self.language = language
        self._model = None
        self._load_thread = None
        console.print(f"[dim]STT: Chargement Whisper '{model_size}' en cours...[/dim]")
        self._load_model_async()

    def _load_model_async(self):
        """Charge le modèle dans un thread de fond pour ne pas bloquer."""
        def load():
            try:
                from faster_whisper import WhisperModel
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8"  # Optimisé CPU, RAM réduite
                )
                console.print(f"[green]✓ STT Whisper '{self.model_size}' chargé[/green]")
            except ImportError:
                console.print(
                    "[yellow]⚠ faster-whisper non installé. "
                    "Installez avec: pip install faster-whisper[/yellow]"
                )
            except Exception as e:
                console.print(f"[red]Erreur chargement Whisper: {e}[/red]")

        self._load_thread = threading.Thread(target=load, daemon=True)
        self._load_thread.start()

    def _ensure_model_loaded(self):
        """Attend que le modèle soit chargé."""
        if self._load_thread and self._load_thread.is_alive():
            console.print("[dim]En attente du chargement STT...[/dim]")
            self._load_thread.join(timeout=60)

    def transcribe_file(self, audio_path: str) -> str:
        """Transcrit un fichier audio en texte."""
        self._ensure_model_loaded()
        if self._model is None:
            return ""
        try:
            segments, info = self._model.transcribe(
                audio_path,
                beam_size=5,
                language=self.language,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500)
            )
            text = " ".join(seg.text.strip() for seg in segments)
            return text.strip()
        except Exception as e:
            console.print(f"[red]Erreur transcription: {e}[/red]")
            return ""

    def transcribe_from_microphone(self, duration_seconds: int = 5) -> str:
        """
        Enregistre depuis le microphone et transcrit.
        Utilise sounddevice pour l'enregistrement.
        """
        try:
            import sounddevice as sd
            import soundfile as sf
            import numpy as np

            console.print(
                f"[bold yellow]🎤 Parlez maintenant ({duration_seconds}s)...[/bold yellow]"
            )

            sample_rate = 16000
            recording = sd.rec(
                int(duration_seconds * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="float32"
            )
            sd.wait()  # Attendre la fin de l'enregistrement

            # Sauvegarder temporairement
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            sf.write(tmp_path, recording, sample_rate)
            text = self.transcribe_file(tmp_path)

            # Nettoyer
            os.unlink(tmp_path)
            return text

        except ImportError:
            console.print(
                "[yellow]⚠ sounddevice/soundfile non installé. "
                "Mode texte uniquement.[/yellow]"
            )
            return ""
        except Exception as e:
            console.print(f"[red]Erreur microphone: {e}[/red]")
            return ""


# ============================================================
# TTS - Text-to-Speech avec piper (100% local)
# ============================================================

class TextToSpeech:
    """
    Moteur TTS local basé sur piper-tts.
    Voix française naturelle, traitement entièrement local.
    Fallback sur pyttsx3 si piper non disponible.
    """

    def __init__(
        self,
        voice_model_path: str = "./voices/fr_FR-upmc-medium.onnx",
        speed: float = 0.9  # Légèrement plus lent pour bonne compréhension
    ):
        self.voice_model_path = voice_model_path
        self.speed = speed
        self._piper_available = self._check_piper()
        self._fallback_engine = None

        if not self._piper_available:
            self._init_fallback()

    def _check_piper(self) -> bool:
        """Vérifie si piper-tts est disponible."""
        try:
            # Vérifier le binaire piper
            result = subprocess.run(
                ["piper", "--version"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                voice_path = Path(self.voice_model_path)
                if not voice_path.exists():
                    console.print(
                        f"[yellow]⚠ Modèle voix piper introuvable: {self.voice_model_path}[/yellow]\n"
                        f"[dim]Téléchargez depuis: https://github.com/rhasspy/piper/blob/master/VOICES.md[/dim]"
                    )
                    return False
                console.print("[green]✓ TTS piper disponible[/green]")
                return True
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Essayer via le module Python piper-tts
        try:
            import piper
            console.print("[green]✓ TTS piper-tts (Python) disponible[/green]")
            return True
        except ImportError:
            pass

        return False

    def _init_fallback(self):
        """Initialise le moteur TTS de secours (pyttsx3)."""
        try:
            import pyttsx3
            self._fallback_engine = pyttsx3.init()
            self._fallback_engine.setProperty("rate", 130)  # Débit lent

            # Chercher une voix française
            voices = self._fallback_engine.getProperty("voices")
            for voice in voices:
                if "fr" in voice.id.lower() or "french" in voice.name.lower():
                    self._fallback_engine.setProperty("voice", voice.id)
                    break

            console.print("[yellow]⚠ TTS: utilisation pyttsx3 (voix système)[/yellow]")
        except ImportError:
            console.print(
                "[yellow]⚠ TTS non disponible. "
                "Installez piper-tts ou pyttsx3[/yellow]"
            )

    def speak(self, text: str):
        """Synthétise le texte en parole."""
        if not text:
            return

        if self._piper_available:
            self._speak_piper(text)
        elif self._fallback_engine:
            self._speak_fallback(text)
        else:
            # Mode silencieux — affichage seulement
            console.print(f"[dim italic]🔇 (TTS désactivé) {text}[/dim italic]")

    def _speak_piper(self, text: str):
        """Synthèse via piper-tts."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            # Commande piper
            cmd = [
                "piper",
                "--model", self.voice_model_path,
                "--output_file", tmp_path,
                "--length_scale", str(1.0 / self.speed)  # Vitesse
            ]

            result = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=30
            )

            if result.returncode == 0:
                self._play_audio(tmp_path)

            os.unlink(tmp_path)

        except Exception as e:
            console.print(f"[dim yellow]TTS piper: {e}[/dim yellow]")
            if self._fallback_engine:
                self._speak_fallback(text)

    def _speak_fallback(self, text: str):
        """Synthèse via pyttsx3 (fallback)."""
        try:
            self._fallback_engine.say(text)
            self._fallback_engine.runAndWait()
        except Exception as e:
            console.print(f"[dim red]TTS fallback erreur: {e}[/dim red]")

    def _play_audio(self, file_path: str):
        """Joue un fichier audio WAV."""
        try:
            import sounddevice as sd
            import soundfile as sf
            data, samplerate = sf.read(file_path)
            sd.play(data, samplerate)
            sd.wait()
        except ImportError:
            try:
                # Fallback winsound Windows
                import winsound
                winsound.PlaySound(file_path, winsound.SND_FILENAME)
            except Exception:
                pass
        except Exception as e:
            console.print(f"[dim red]Lecture audio: {e}[/dim red]")


# ============================================================
# Interface vocale unifiée
# ============================================================

class VoiceInterface:
    """
    Interface vocale complète : STT + TTS
    Utilisée par le Module A (Communication Émotionnelle)
    """

    def __init__(
        self,
        stt_model: str = "small",
        language: str = "fr",
        voice_model_path: str = "./voices/fr_FR-upmc-medium.onnx",
        voice_enabled: bool = True
    ):
        self.language = language
        self.voice_enabled = voice_enabled
        self.stt = SpeechToText(model_size=stt_model, language=language)
        self.tts = TextToSpeech(voice_model_path=voice_model_path) if voice_enabled else None

    def listen(self, duration: int = 5) -> str:
        """Écoute le microphone et retourne le texte transcrit."""
        return self.stt.transcribe_from_microphone(duration_seconds=duration)

    def speak(self, text: str):
        """Prononce le texte."""
        if self.tts and self.voice_enabled:
            self.tts.speak(text)

    def listen_and_respond(self, response_text: str, listen_duration: int = 5) -> str:
        """Lit la réponse à voix haute puis écoute la prochaine entrée."""
        self.speak(response_text)
        return self.listen(duration=listen_duration)
