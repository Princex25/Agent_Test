"""
utils.py — Cognitive Companion
Utilitaires pour la gestion des sessions ADK, l'affichage terminal, et l'historique.
Inspiré de : Ref/8-stateful-multi-agent/utils.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from google.genai import types

console = Console()


# ============================================================
# Chargement du profil patient
# ============================================================

def load_patient_profile(profile_path: str = "./patient_profile.json") -> dict:
    """Charge le profil patient depuis un fichier JSON."""
    path = Path(profile_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    # Profil par défaut minimal
    return {
        "patient": {"prenom": "Patient", "age": 75, "stade_alzheimer": "leger"},
        "souvenirs_importants": [],
        "medicaments": [],
        "routine_journaliere": {},
        "preferences": {"ton": "doux_et_patient", "themes_positifs": []}
    }


# ============================================================
# Gestion de l'historique d'interaction (state ADK)
# ============================================================

def update_interaction_history(
    session_service, app_name: str, user_id: str, session_id: str, entry: dict
):
    """Ajoute une entrée à l'historique d'interaction dans le state de session."""
    try:
        session = session_service.get_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        interaction_history = session.state.get("interaction_history", [])

        if "timestamp" not in entry:
            entry["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        interaction_history.append(entry)
        updated_state = session.state.copy()
        updated_state["interaction_history"] = interaction_history

        session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            state=updated_state,
        )
    except Exception as e:
        console.print(f"[red]Erreur mise à jour historique: {e}[/red]")


def add_user_message_to_history(
    session_service, app_name: str, user_id: str, session_id: str, message: str
):
    """Ajoute un message utilisateur à l'historique."""
    update_interaction_history(
        session_service, app_name, user_id, session_id,
        {"action": "patient_message", "message": message}
    )


def add_agent_response_to_history(
    session_service, app_name: str, user_id: str, session_id: str,
    agent_name: str, response: str
):
    """Ajoute une réponse agent à l'historique."""
    update_interaction_history(
        session_service, app_name, user_id, session_id,
        {"action": "agent_response", "agent": agent_name, "response": response}
    )


# ============================================================
# Affichage Terminal (Rich)
# ============================================================

def display_welcome(patient_name: str):
    """Affiche le message de bienvenue."""
    console.print(Panel.fit(
        f"[bold cyan]🧠 Cognitive Companion[/bold cyan]\n"
        f"[dim]Agent IA d'accompagnement Alzheimer[/dim]\n\n"
        f"[green]Bonjour [bold]{patient_name}[/bold] ! Je suis là pour vous aider.[/green]",
        border_style="cyan"
    ))


def display_agent_response(response: str, agent_name: str = "Companion"):
    """Affiche la réponse de l'agent avec formatage Rich."""
    emoji = "🤗" if "module_a" in agent_name.lower() else "🧩"
    console.print(Panel(
        Text(response, style="bold white"),
        title=f"{emoji} [cyan]{agent_name}[/cyan]",
        border_style="blue",
        padding=(1, 2)
    ))


def display_patient_input(text: str, mode: str = "text"):
    """Affiche le message du patient."""
    icon = "🎤" if mode == "voice" else "💬"
    console.print(f"\n{icon} [bold yellow]Vous :[/bold yellow] {text}\n")


def display_state_info(session_service, app_name: str, user_id: str, session_id: str):
    """Affiche l'état de session de manière lisible."""
    try:
        session = session_service.get_session(
            app_name=app_name, user_id=user_id, session_id=session_id
        )
        state = session.state

        info_lines = []
        if "patient_name" in state:
            info_lines.append(f"👤 Patient: {state['patient_name']}")
        if "current_module" in state:
            info_lines.append(f"📊 Module actif: {state['current_module']}")
        if "emotional_state" in state:
            info_lines.append(f"💛 État émotionnel: {state['emotional_state']}")
        if "session_duration" in state:
            info_lines.append(f"⏱ Durée session: {state['session_duration']} min")

        hist = state.get("interaction_history", [])
        info_lines.append(f"💬 Échanges: {len(hist)}")

        console.print(Panel(
            "\n".join(info_lines),
            title="[dim]État Session[/dim]",
            border_style="dim",
            padding=(0, 1)
        ))
    except Exception as e:
        console.print(f"[dim red]Info état non disponible: {e}[/dim red]")


# ============================================================
# Runner asynchrone (compatible ADK)
# ============================================================

async def process_agent_response(event) -> str | None:
    """Traite un événement de réponse agent et retourne le texte final."""
    final_response = None

    if event.is_final_response():
        if (event.content and event.content.parts
                and hasattr(event.content.parts[0], "text")
                and event.content.parts[0].text):
            final_response = event.content.parts[0].text.strip()

    return final_response


async def call_agent_async(runner, user_id: str, session_id: str, query: str) -> str:
    """
    Appelle l'agent de manière asynchrone et retourne la réponse finale.
    Adapté de Ref/8-stateful-multi-agent/utils.py
    """
    content = types.Content(role="user", parts=[types.Part(text=query)])

    final_response_text = ""
    agent_name = "cognitive_companion"

    try:
        async for event in runner.run_async(
            user_id=user_id, session_id=session_id, new_message=content
        ):
            if event.author:
                agent_name = event.author

            response = await process_agent_response(event)
            if response:
                final_response_text = response

    except Exception as e:
        console.print(f"[bold red]Erreur agent: {e}[/bold red]")
        final_response_text = (
            "Je suis désolé, j'ai eu un problème. "
            "Pourriez-vous répéter s'il vous plaît ?"
        )

    if final_response_text:
        display_agent_response(final_response_text, agent_name)

    return final_response_text
