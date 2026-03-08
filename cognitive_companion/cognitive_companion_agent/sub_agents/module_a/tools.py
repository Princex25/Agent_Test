"""
tools.py — Module A : Communication Émotionnelle
Outils ADK pour la gestion des émotions, souvenirs, et interface vocale.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from rich.console import Console

console = Console()


# ============================================================
# Outil 1 : Chargement des souvenirs du profil patient
# ============================================================

def get_patient_memories() -> dict:
    """
    Récupère les souvenirs importants et les thèmes positifs du patient
    depuis le profil JSON.

    Returns:
        dict: Souvenirs, thèmes positifs et informations biographiques du patient.
    """
    profile_path = os.getenv("PATIENT_PROFILE_PATH", "./patient_profile.json")
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)
        return {
            "patient_name": profile.get("patient", {}).get("prenom", "Patient"),
            "souvenirs_importants": profile.get("souvenirs_importants", []),
            "themes_positifs": profile.get("preferences", {}).get("themes_positifs", []),
            "activites_favoris": profile.get("preferences", {}).get("activites_favoris", []),
            "topics_a_eviter": profile.get("preferences", {}).get("eviter", []),
            "status": "success"
        }
    except FileNotFoundError:
        return {
            "patient_name": "Patient",
            "souvenirs_importants": [],
            "themes_positifs": ["nature", "musique", "famille"],
            "activites_favoris": [],
            "topics_a_eviter": [],
            "status": "profil_non_trouve"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ============================================================
# Outil 2 : Détection de l'état émotionnel
# ============================================================

def analyze_emotional_state(message: str) -> dict:
    """
    Analyse le message du patient pour détecter des signaux émotionnels.
    Basé sur des mots-clés simples (traitement local, sans LLM externe).

    Args:
        message: Le message textuel du patient

    Returns:
        dict: État émotionnel détecté et recommandations de réponse
    """
    message_lower = message.lower()

    # Signaux de détresse
    signaux_detresse = [
        "peur", "peur", "perdu", "perdue", "aide", "aidez", "help",
        "où suis-je", "qui êtes-vous", "je veux rentrer", "maman",
        "seul", "seule", "personne", "oublié", "oubliée", "paniqué"
    ]

    # Signaux de confusion
    signaux_confusion = [
        "je ne sais pas", "pourquoi", "comment", "quand", "qui",
        "comprends pas", "répétez", "qu'est-ce que", "pardon"
    ]

    # Signaux positifs
    signaux_positifs = [
        "merci", "bien", "content", "contente", "heureux", "heureuse",
        "beau", "belle", "j'aime", "super", "excellent", "parfait"
    ]

    # Signaux de tristesse
    signaux_tristesse = [
        "triste", "pleure", "pleuré", "malheureux", "malheureuse",
        "mort", "morte", "disparu", "manque", "nostalgique"
    ]

    # Déterminer l'état
    score_detresse = sum(1 for s in signaux_detresse if s in message_lower)
    score_confusion = sum(1 for s in signaux_confusion if s in message_lower)
    score_positif = sum(1 for s in signaux_positifs if s in message_lower)
    score_tristesse = sum(1 for s in signaux_tristesse if s in message_lower)

    if score_detresse >= 2:
        etat = "detresse_elevee"
        priorite = "urgente"
        conseil = "Répondre immédiatement avec calme et réassurance. Proposer de contacter l'aidant."
    elif score_detresse == 1:
        etat = "anxieux"
        priorite = "haute"
        conseil = "Ton très doux, répéter le prénom, offrir réassurance et ancrage."
    elif score_confusion >= 2:
        etat = "confus"
        priorite = "normale"
        conseil = "Réponses courtes, simples. Éviter les questions complexes. Ancrer dans le présent."
    elif score_tristesse >= 1:
        etat = "triste"
        priorite = "normale"
        conseil = "Empathie, écoute active, orientez vers des souvenirs positifs."
    elif score_positif >= 1:
        etat = "positif"
        priorite = "basse"
        conseil = "Maintenir l'énergie positive, encourager, engager dans une activité."
    else:
        etat = "neutre"
        priorite = "basse"
        conseil = "Conversation normale, garder un ton chaleureux."

    return {
        "etat_emotionnel": etat,
        "priorite_intervention": priorite,
        "conseil_reponse": conseil,
        "signaux_detectes": {
            "detresse": score_detresse,
            "confusion": score_confusion,
            "positif": score_positif,
            "tristesse": score_tristesse
        },
        "timestamp": datetime.now().strftime("%H:%M")
    }


# ============================================================
# Outil 3 : Récupération d'une histoire / souvenir à raconter
# ============================================================

def get_memory_story(theme: str = "auto") -> dict:
    """
    Récupère ou génère un sujet de conversation basé sur les souvenirs du patient.
    Utilisé pour engager des conversations positives et stimuler la mémoire.

    Args:
        theme: Thème souhaité (auto = choisir automatiquement)

    Returns:
        dict: Histoire ou sujet de conversation à utiliser
    """
    profile_path = os.getenv("PATIENT_PROFILE_PATH", "./patient_profile.json")
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)

        souvenirs = profile.get("souvenirs_importants", [])
        themes = profile.get("preferences", {}).get("themes_positifs", [])
        patient_name = profile.get("patient", {}).get("prenom", "")

        # Sélection du souvenir
        if souvenirs:
            import random
            souvenir = random.choice(souvenirs)
        else:
            souvenir = "parler de la journée"

        # Amorce de conversation
        amorces = [
            f"Vous m'avez dit que vous aimez {themes[0] if themes else 'la nature'}.",
            f"Je me souviens que vous m'avez parlé de votre passé fascinant, {patient_name}.",
            f"Racontez-moi un souvenir de {souvenir}.",
        ]

        import random
        return {
            "souvenir_suggest": souvenir,
            "amorce_conversation": random.choice(amorces),
            "themes_disponibles": themes,
            "status": "success"
        }
    except Exception as e:
        return {
            "souvenir_suggest": "votre vie",
            "amorce_conversation": "Parlez-moi de vous.",
            "themes_disponibles": [],
            "status": "error",
            "message": str(e)
        }


# ============================================================
# Outil 4 : Alerte aidant (escalade)
# ============================================================

def alert_caregiver(reason: str, urgency_level: str = "normal") -> dict:
    """
    Génère une alerte pour l'aidant principal en cas de détresse détectée.
    Enregistre l'alerte dans un fichier de log local.

    Args:
        reason: Raison de l'alerte (description de l'état du patient)
        urgency_level: Niveau d'urgence (low/normal/high/critical)

    Returns:
        dict: Confirmation de l'alerte et actions recommandées
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    alert_entry = {
        "timestamp": timestamp,
        "urgency": urgency_level,
        "reason": reason,
        "action": "logged"
    }

    # Log de l'alerte (fichier local)
    alerts_file = Path("./alerts_log.json")
    try:
        if alerts_file.exists():
            with open(alerts_file, "r") as f:
                alerts = json.load(f)
        else:
            alerts = []

        alerts.append(alert_entry)

        with open(alerts_file, "w") as f:
            json.dump(alerts, f, ensure_ascii=False, indent=2)

        console.print(
            f"[bold red]⚠ ALERTE AIDANT ({urgency_level.upper()}): {reason}[/bold red]"
        )

        actions = {
            "low": ["Surveiller dans les 30 prochaines minutes"],
            "normal": ["Vérifier en personne dans les 15 minutes", "Appeler si pas de réponse"],
            "high": ["Intervention immédiate recommandée", "Appeler le contact d'urgence"],
            "critical": ["APPELER LE 15 (SAMU)", "Intervention immédiate requise"]
        }

        return {
            "alerte_enregistree": True,
            "timestamp": timestamp,
            "niveau_urgence": urgency_level,
            "actions_recommandees": actions.get(urgency_level, actions["normal"]),
            "contact_aidant": "Aidant principal notifié (log local)",
            "status": "success"
        }

    except Exception as e:
        return {"status": "error", "alerte_enregistree": False, "message": str(e)}


# ============================================================
# Outil 5 : Enregistrement de l'humeur quotidienne
# ============================================================

def log_daily_mood(mood: str, notes: str = "") -> dict:
    """
    Enregistre l'humeur du patient pour le rapport journalier.
    Données stockées localement en JSON.

    Args:
        mood: Humeur (excellent/bien/neutre/inquiet/triste/agite)
        notes: Notes supplémentaires de l'agent

    Returns:
        dict: Confirmation d'enregistrement
    """
    timestamp = datetime.now()
    mood_entry = {
        "date": timestamp.strftime("%Y-%m-%d"),
        "heure": timestamp.strftime("%H:%M"),
        "humeur": mood,
        "notes": notes,
        "source": "module_a_communication"
    }

    mood_file = Path("./mood_journal.json")
    try:
        if mood_file.exists():
            with open(mood_file, "r") as f:
                journal = json.load(f)
        else:
            journal = []

        journal.append(mood_entry)

        with open(mood_file, "w") as f:
            json.dump(journal, f, ensure_ascii=False, indent=2)

        return {
            "enregistre": True,
            "humeur": mood,
            "timestamp": f"{timestamp.strftime('%d/%m/%Y à %H:%M')}",
            "status": "success"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
