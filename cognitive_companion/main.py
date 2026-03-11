"""
main.py — Cognitive Companion Agent
Point d'entrée principal avec interface CLI interactive.

Modes disponibles :
  - Mode Texte (défaut) : interaction via terminal
  - Mode Voix : STT + TTS local (faster-whisper + piper)
  - Mode Web : lancer avec `adk web` depuis ce dossier

ref: Ref/8-stateful-multi-agent/main.py
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt

# Charger les variables d'environnement AVANT tout import d'agent
load_dotenv()

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

from cognitive_companion_agent.agent import root_agent
from utils import (
    load_patient_profile,
    add_user_message_to_history,
    add_agent_response_to_history,
    display_welcome,
    display_patient_input,
    call_agent_async,
)

console = Console()

# ============================================================
# Configuration Application
# ============================================================
APP_NAME = os.getenv("APP_NAME", "CognitiveCompanion")
APP_VERSION = "1.0.0"

# ============================================================
# Initialisation de l'état initial de session
# ref: Ref/8-stateful-multi-agent/main.py
# ============================================================

def build_initial_state(patient_profile: dict) -> dict:
    """Construit l'état initial ADK à partir du profil patient."""
    patient = patient_profile.get("patient", {})
    return {
        # Informations patient (injectées dans les prompts des agents)
        "patient_name": patient.get("prenom", "Patient"),
        "stade_alzheimer": patient.get("stade_alzheimer", "modere"),
        "aidant_principal": patient.get("aidant_principal", "Aidant"),

        # État de session
        "current_module": "none",
        "emotional_state": "neutre",
        "last_mood": "neutre",
        "session_duration": 0,

        # Historique d'interaction (pour la mémoire inter-agents)
        # ref: Ref/8-stateful-multi-agent/main.py
        "interaction_history": [],

        # Informations proches pour le module A
        "souvenirs_importants": patient_profile.get("souvenirs_importants", []),
        "themes_positifs": patient_profile.get("preferences", {}).get("themes_positifs", []),
    }


# ============================================================
# Mode Texte (CLI)
# ============================================================

async def run_text_mode(
    runner: Runner,
    session_service: InMemorySessionService,
    user_id: str,
    session_id: str,
    patient_name: str
):
    """Lance le mode conversationnel texte."""
    display_welcome(patient_name)
    console.print(
        "[dim]Mode : Texte | Tapez 'quit' pour quitter, "
        "'rapport' pour générer un rapport journalier[/dim]\n"
    )

    # Message d'accueil automatique
    welcome_msg = (
        f"Bonjour {patient_name} ! Comment allez-vous aujourd'hui ?"
    )

    # Appel initial pour accueillir le patient
    await call_agent_async(runner, user_id, session_id, welcome_msg)

    while True:
        try:
            user_input = Prompt.ask(f"\n[bold yellow]💬 {patient_name}[/bold yellow]")

            if not user_input.strip():
                continue

            if user_input.lower() in ["quit", "exit", "quitter", "au revoir", "bye"]:
                console.print(
                    Panel(
                        f"[green]Au revoir {patient_name} ! À bientôt ! 👋[/green]",
                        border_style="green"
                    )
                )
                break

            # Commande spéciale : rapport aidant
            if user_input.lower() in ["rapport", "report", "résumé"]:
                await call_agent_async(
                    runner, user_id, session_id,
                    "Génère un rapport journalier complet pour l'aidant."
                )
                continue

            # Enregistrer le message utilisateur dans l'historique
            add_user_message_to_history(
                session_service, APP_NAME, user_id, session_id, user_input
            )

            display_patient_input(user_input, mode="text")

            # Appeler l'agent
            response = await call_agent_async(runner, user_id, session_id, user_input)

            if response:
                add_agent_response_to_history(
                    session_service, APP_NAME, user_id, session_id,
                    "cognitive_companion", response
                )

        except KeyboardInterrupt:
            console.print("\n[dim]Session interrompue.[/dim]")
            break
        except EOFError:
            break


# ============================================================
# Mode Voix (STT + TTS)
# ============================================================

async def run_voice_mode(
    runner: Runner,
    session_service: InMemorySessionService,
    user_id: str,
    session_id: str,
    patient_name: str
):
    """Lance le mode conversationnel vocal avec gestion des interruptions."""
    try:
        from voice_io import VoiceInterface
        voice = VoiceInterface(
            stt_model=os.getenv("WHISPER_MODEL_SIZE", "tiny"),
            language=os.getenv("WHISPER_LANGUAGE", "fr"),
            voice_model_path=os.getenv("PIPER_VOICE_PATH", "./voices/fr_FR-upmc-medium.onnx"),
            voice_enabled=True
        )
    except Exception as e:
        console.print(f"[red]Erreur initialisation voix: {e}[/red]")
        console.print("[yellow]Basculement en mode texte...[/yellow]")
        await run_text_mode(runner, session_service, user_id, session_id, patient_name)
        return

    display_welcome(patient_name)
    language = os.getenv("WHISPER_LANGUAGE", "fr")
    
    if language == "en":
        console.print("[dim]Mode: Voice | Speak naturally — Ctrl+C to quit[/dim]\n")
        welcome_text = f"Hello {patient_name}! I am here to keep you company."
    else:
        console.print("[dim]Mode : Voix | Parlez naturellement — Ctrl+C pour quitter[/dim]\n")
        welcome_text = f"Bonjour {patient_name} ! Je suis là pour vous tenir compagnie."

    # Message d'accueil vocal (non interruptible — premier contact)
    voice.speak(welcome_text, interruptible=False)

    # Appel initial pour initialiser le contexte de l'agent
    await call_agent_async(runner, user_id, session_id, welcome_text)

    while True:
        try:
            # ── Écoute intelligente VAD (pas de fenêtre fixe) ────────────
            transcription = voice.listen()

            if not transcription:
                # Aucune parole → réécoute silencieusement
                continue

            display_patient_input(transcription, mode="voice")

            # ── Vérification arrêt ────────────────────────────────────────
            stop_words = ["au revoir", "arrêt", "arrête", "stop", "quitter", "termine"]
            if any(word in transcription.lower() for word in stop_words):
                farewell = f"Au revoir {patient_name} ! Prenez bien soin de vous !"
                voice.speak(farewell, interruptible=False)
                console.print(Panel(farewell, border_style="green"))
                break

            # ── Enregistrer dans l'historique ─────────────────────────────
            add_user_message_to_history(
                session_service, APP_NAME, user_id, session_id, transcription
            )

            # ── Appeler l'agent ───────────────────────────────────────────
            response = await call_agent_async(runner, user_id, session_id, transcription)

            # ── Lire la réponse à voix haute (interruptible) ──────────────
            if response:
                voice.speak(response, interruptible=True)

                if voice.was_interrupted():
                    # Le patient a interrompu → réécoute immédiatement
                    console.print("[dim]↩ Ré-écoute après interruption...[/dim]")
                else:
                    add_agent_response_to_history(
                        session_service, APP_NAME, user_id, session_id,
                        "cognitive_companion", response
                    )

        except KeyboardInterrupt:
            console.print("\n[dim]Session vocale terminée.[/dim]")
            break



# ============================================================
# Vérification des prérequis
# ============================================================

def check_prerequisites() -> bool:
    """Vérifie que les éléments essentiels sont configurés."""
    issues = []

    # Clé OpenRouter
    if not os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY") == "your_openrouter_api_key_here":
        issues.append("❌ OPENROUTER_API_KEY non configuré dans .env")

    # Profil patient
    profile_path = os.getenv("PATIENT_PROFILE_PATH", "./patient_profile.json")
    if not Path(profile_path).exists():
        issues.append(f"⚠ Profil patient non trouvé: {profile_path} (profil par défaut utilisé)")

    if issues:
        console.print(Panel(
            "\n".join(issues) + "\n\n[dim]Consultez .env.example pour la configuration[/dim]",
            title="[bold red]⚠ Configuration[/bold red]",
            border_style="yellow"
        ))
        if any("❌" in i for i in issues):
            return False

    return True


# ============================================================
# Point d'Entrée Principal
# ============================================================

async def main_async():
    """Fonction principale asynchrone."""

    console.print(Panel.fit(
        "[bold cyan]🧠 COGNITIVE COMPANION[/bold cyan]\n"
        f"[dim]Version {APP_VERSION} — Agent IA pour Alzheimer[/dim]\n"
        "[dim]Architecture : Google ADK + LiteLLM + OpenRouter (100% Gratuit)[/dim]",
        border_style="cyan"
    ))

    # Vérification prérequis
    if not check_prerequisites():
        console.print("[bold red]Programme arrêté. Configurez d'abord votre fichier .env[/bold red]")
        sys.exit(1)

    # Chargement profil patient
    profile_path = os.getenv("PATIENT_PROFILE_PATH", "./patient_profile.json")
    patient_profile = load_patient_profile(profile_path)
    patient_name = patient_profile.get("patient", {}).get("prenom", "Patient")

    # Choix du mode
    console.print(f"\n[green]Patient : {patient_name}[/green]")
    console.print("\nModes disponibles :")
    console.print("  [bold]1[/bold] - Mode Texte (recommandé pour débuter)")
    console.print("  [bold]2[/bold] - Mode Voix (STT + TTS local)")
    console.print("  [bold]web[/bold] - Lancer via ADK Web UI (adk web)")

    mode_choice = Prompt.ask(
        "\nChoisissez le mode / Choose mode",
        choices=["1", "2", "web"],
        default="1"
    )

    if mode_choice == "2":
        lang_choice = Prompt.ask(
            "Langue / Language",
            choices=["fr", "en"],
            default="fr"
        )
        if lang_choice == "en":
            os.environ["WHISPER_LANGUAGE"] = "en"
            os.environ["PIPER_VOICE_PATH"] = "./voices/en_US-lessac-medium.onnx"
        else:
            os.environ["WHISPER_LANGUAGE"] = "fr"
            os.environ["PIPER_VOICE_PATH"] = "./voices/fr_FR-upmc-medium.onnx"

    if mode_choice == "web":
        console.print(Panel(
            "Lancez l'interface web avec :\n\n"
            "[bold cyan]adk web[/bold cyan]\n\n"
            "Puis ouvrez : http://localhost:8000\n"
            "Sélectionnez 'cognitive_companion_agent' dans le menu",
            title="Mode Web ADK",
            border_style="cyan"
        ))
        return

    # ===== Initialisation Session ADK =====
    # ref: Ref/8-stateful-multi-agent/main.py
    session_service = InMemorySessionService()
    initial_state = build_initial_state(patient_profile)
    USER_ID = f"patient_{patient_name.lower().replace(' ', '_')}"

    # Créer la session avec l'état initial
    new_session = session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        state=initial_state,
    )
    SESSION_ID = new_session.id
    console.print(f"[dim]Session créée: {SESSION_ID}[/dim]")

    # ===== Runner ADK =====
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    # ===== Lancement selon le mode =====
    if mode_choice == "1":
        await run_text_mode(runner, session_service, USER_ID, SESSION_ID, patient_name)
    elif mode_choice == "2":
        await run_voice_mode(runner, session_service, USER_ID, SESSION_ID, patient_name)

    # ===== Fin de session =====
    try:
        final_session = session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
        )
        nb_interactions = len(final_session.state.get("interaction_history", []))
        console.print(Panel(
            f"Session terminée\n"
            f"[green]Patient : {patient_name}[/green]\n"
            f"[cyan]Interactions : {nb_interactions}[/cyan]\n"
            f"[dim]Mode : {'Texte' if mode_choice == '1' else 'Voix'}[/dim]",
            title="📊 Résumé Session",
            border_style="blue"
        ))
    except Exception:
        pass


def main():
    """Point d'entrée synchrone."""
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
