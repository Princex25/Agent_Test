"""
tools.py — Module B : Support Cognitif & Orientation
Outils ADK pour l'orientation temporo-spatiale, les exercices cognitifs,
les rappels médicamenteux et les rapports de santé.
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path


# ============================================================
# Outil 1 : Orientation temporo-spatiale
# ============================================================

def get_temporal_orientation() -> dict:
    """
    Fournit les informations d'orientation temporelle complètes.
    Date, heure, jour de la semaine, saison — pour ancrer le patient dans le présent.

    Returns:
        dict: Informations temporelles formatées en français
    """
    now = datetime.now()

    jours = {
        0: "lundi", 1: "mardi", 2: "mercredi", 3: "jeudi",
        4: "vendredi", 5: "samedi", 6: "dimanche"
    }

    mois = {
        1: "janvier", 2: "février", 3: "mars", 4: "avril",
        5: "mai", 6: "juin", 7: "juillet", 8: "août",
        9: "septembre", 10: "octobre", 11: "novembre", 12: "décembre"
    }

    # Déterminer la saison
    mois_num = now.month
    if mois_num in [12, 1, 2]:
        saison = "hiver"
    elif mois_num in [3, 4, 5]:
        saison = "printemps"
    elif mois_num in [6, 7, 8]:
        saison = "été"
    else:
        saison = "automne"

    # Partie de la journée
    heure = now.hour
    if 5 <= heure < 12:
        partie_jour = "matin"
    elif 12 <= heure < 14:
        partie_jour = "midi"
    elif 14 <= heure < 18:
        partie_jour = "après-midi"
    elif 18 <= heure < 22:
        partie_jour = "soir"
    else:
        partie_jour = "nuit"

    return {
        "jour_semaine": jours[now.weekday()],
        "jour_mois": now.day,
        "mois": mois[now.month],
        "annee": now.year,
        "heure": now.strftime("%H:%M"),
        "saison": saison,
        "partie_jour": partie_jour,
        "phrase_complete": (
            f"Aujourd'hui, nous sommes {jours[now.weekday()]} "
            f"{now.day} {mois[now.month]} {now.year}. "
            f"Il est {now.strftime('%H:%M')}. "
            f"Nous sommes en {saison}, c'est le {partie_jour}."
        ),
        "status": "success"
    }


# ============================================================
# Outil 2 : Exercice cognitif adapté
# ============================================================

def generate_cognitive_exercise(
    type_exercice: str = "auto",
    difficulte: str = "facile"
) -> dict:
    """
    Génère un exercice cognitif adapté au stade Alzheimer.
    Exercices calibrés pour stimuler sans frustrer.

    Args:
        type_exercice: Type d'exercice (chiffres/couleurs/mots/animaux/auto)
        difficulte: Niveau (tres_facile/facile/moyen)

    Returns:
        dict: Exercice avec question, réponse et encouragements
    """

    exercices = {
        "chiffres": {
            "tres_facile": [
                {"question": "Combien font 2 + 2 ?", "reponse": "4", "indice": "Comptez sur vos doigts"},
                {"question": "Dites-moi un chiffre entre 1 et 5.", "reponse": "libre", "indice": None},
                {"question": "Combien vous avez de mains ?", "reponse": "2", "indice": "Regardez vos mains"},
            ],
            "facile": [
                {"question": "Combien font 5 + 3 ?", "reponse": "8", "indice": "5, 6, 7, 8..."},
                {"question": "Comptez de 1 à 10.", "reponse": "1,2,3...", "indice": None},
                {"question": "Quelle année sommes-nous ?", "reponse": str(datetime.now().year), "indice": "Regardez autour de vous"},
            ],
        },
        "couleurs": {
            "tres_facile": [
                {"question": "De quelle couleur est le ciel quand il fait beau ?", "reponse": "bleu", "indice": "La couleur de l'eau"},
                {"question": "De quelle couleur sont les feuilles au printemps ?", "reponse": "vert", "indice": "La couleur de l'herbe"},
                {"question": "De quelle couleur est le soleil ?", "reponse": "jaune", "indice": "La couleur du citron"},
            ],
            "facile": [
                {"question": "Citez 3 couleurs différentes.", "reponse": "libre", "indice": None},
                {"question": "De quelle couleur sont les roses rouges ?", "reponse": "rouge", "indice": "La couleur du sang"},
                {"question": "Quelle couleur obtient-on en mélangeant bleu et jaune ?", "reponse": "vert", "indice": "La couleur des arbres"},
            ],
        },
        "animaux": {
            "tres_facile": [
                {"question": "Quel animal dit 'meow' ?", "reponse": "le chat", "indice": "Il ronronne"},
                {"question": "Quel animal dit 'ouaf' ?", "reponse": "le chien", "indice": "Votre fidèle ami"},
                {"question": "Quel oiseau est blanc et dit 'cot-cot' ?", "reponse": "la poule", "indice": "Elle pond des œufs"},
            ],
            "facile": [
                {"question": "Nommez 3 animaux de la ferme.", "reponse": "libre", "indice": "Vache, cochon, mouton..."},
                {"question": "Quel est l'animal le plus grand du monde ?", "reponse": "la baleine bleue", "indice": "Il vit dans la mer"},
                {"question": "Nommez un animal rayé noir et blanc.", "reponse": "le zèbre", "indice": "Il ressemble à un cheval"},
            ],
        },
        "mots": {
            "tres_facile": [
                {"question": "Donnez un prénom féminin.", "reponse": "libre", "indice": "Marie ? Sophie ? Anne ?"},
                {"question": "Nommez une fleur.", "reponse": "libre", "indice": "Rose, tulipe, marguerite..."},
                {"question": "Nommez un fruit rouge.", "reponse": "libre", "indice": "Fraise ? Cerise ?"},
            ],
            "facile": [
                {"question": "Nommez 3 légumes.", "reponse": "libre", "indice": "Carotte, pomme de terre..."},
                {"question": "Donnez le contraire de 'grand'.", "reponse": "petit", "indice": "Opposé de grand"},
                {"question": "Complétez : La mer est bleue comme le...", "reponse": "ciel", "indice": "Regardez en haut"},
            ],
        }
    }

    # Choisir automatiquement
    if type_exercice == "auto":
        type_exercice = random.choice(list(exercices.keys()))

    if difficulte not in ["tres_facile", "facile", "moyen"]:
        difficulte = "facile"

    type_data = exercices.get(type_exercice, exercices["mots"])
    niveau_data = type_data.get(difficulte, type_data.get("facile", []))

    if not niveau_data:
        niveau_data = [{"question": "Racontez-moi quelque chose que vous aimez.", "reponse": "libre", "indice": None}]

    exercice = random.choice(niveau_data)

    encouragements = [
        "Excellent ! C'est tout à fait ça !",
        "Parfait ! Vous avez très bien répondu !",
        "Bravo ! Vous vous en tirez très bien !",
        "Très bien ! Je suis fier/fière de vous !",
        "C'est correct ! Continuons comme ça !"
    ]

    return {
        "type_exercice": type_exercice,
        "difficulte": difficulte,
        "question": exercice["question"],
        "reponse_attendue": exercice["reponse"],
        "indice": exercice.get("indice"),
        "encouragement_si_correct": random.choice(encouragements),
        "encouragement_si_faux": "C'est difficile parfois. La bonne réponse était : " + str(exercice["reponse"]) if exercice["reponse"] != "libre" else "Bonne réponse ! Il n'y a pas de mauvaise réponse.",
        "status": "success"
    }


# ============================================================
# Outil 3 : Vérification des médicaments
# ============================================================

def check_medication_schedule() -> dict:
    """
    Vérifie le planning de médicaments du patient selon l'heure actuelle.
    Compare l'heure actuelle avec le planning du profil patient.

    Returns:
        dict: Médicaments à prendre maintenant ou prochainement
    """
    profile_path = os.getenv("PATIENT_PROFILE_PATH", "./patient_profile.json")
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)

        medicaments = profile.get("medicaments", [])
        now = datetime.now()
        heure_actuelle = now.strftime("%H:%M")
        heure_num = now.hour * 60 + now.minute

        a_prendre_maintenant = []
        prochains = []

        for med in medicaments:
            heure_med = med.get("heure", "00:00")
            heure_med_parts = heure_med.split(":")
            heure_med_num = int(heure_med_parts[0]) * 60 + int(heure_med_parts[1])

            diff = abs(heure_med_num - heure_num)

            if diff <= 30:  # Dans les 30 minutes
                a_prendre_maintenant.append({
                    "nom": med["nom"],
                    "heure_prevue": heure_med,
                    "urgent": diff <= 5
                })
            elif 0 < heure_med_num - heure_num <= 120:  # Dans les 2 prochaines heures
                prochains.append({
                    "nom": med["nom"],
                    "heure_prevue": heure_med,
                    "dans_minutes": heure_med_num - heure_num
                })

        if a_prendre_maintenant:
            noms = ", ".join([m["nom"] for m in a_prendre_maintenant])
            message = f"C'est l'heure de prendre : {noms}."
        elif prochains:
            prochain_med = min(prochains, key=lambda x: x["dans_minutes"])
            message = (
                f"Prochain médicament : {prochain_med['nom']} "
                f"à {prochain_med['heure_prevue']} "
                f"(dans {prochain_med['dans_minutes']} minutes)."
            )
        else:
            message = "Aucun médicament à prendre pour le moment."

        return {
            "heure_actuelle": heure_actuelle,
            "a_prendre_maintenant": a_prendre_maintenant,
            "prochains_medicaments": prochains,
            "message_rappel": message,
            "status": "success"
        }

    except Exception as e:
        return {"status": "error", "message": str(e), "a_prendre_maintenant": []}


# ============================================================
# Outil 4 : Activité du jour selon la routine
# ============================================================

def get_current_activity() -> dict:
    """
    Identifie l'activité prévue selon la routine journalière du patient.
    Aide le patient à comprendre ce qu'il devrait faire maintenant.

    Returns:
        dict: Activité actuelle et suivante selon le planning
    """
    profile_path = os.getenv("PATIENT_PROFILE_PATH", "./patient_profile.json")
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)

        routine = profile.get("routine_journaliere", {})
        now = datetime.now()
        heure_actuelle = now.hour * 60 + now.minute

        activite_actuelle = None
        activite_suivante = None
        heure_suivante = None

        for heure_str, activite in sorted(routine.items()):
            parts = heure_str.split(":")
            heure_num = int(parts[0]) * 60 + int(parts[1])

            if heure_num <= heure_actuelle:
                activite_actuelle = {"heure": heure_str, "activite": activite}
            elif activite_suivante is None:
                activite_suivante = {"heure": heure_str, "activite": activite}

        if not activite_actuelle and routine:
            # Avant la première activité
            premiere = sorted(routine.items())[0]
            activite_actuelle = {"heure": premiere[0], "activite": "Début de journée"}

        return {
            "activite_actuelle": activite_actuelle,
            "activite_suivante": activite_suivante,
            "heure": now.strftime("%H:%M"),
            "message": (
                f"En ce moment ({now.strftime('%H:%M')}), "
                f"c'est l'heure de : {activite_actuelle['activite'] if activite_actuelle else 'se reposer'}."
                + (f" Ensuite à {activite_suivante['heure']} : {activite_suivante['activite']}."
                   if activite_suivante else "")
            ),
            "status": "success"
        }
    except Exception as e:
        return {
            "activite_actuelle": None,
            "activite_suivante": None,
            "message": "Routine non disponible.",
            "status": "error",
            "message_erreur": str(e)
        }


# ============================================================
# Outil 5 : Génération de rapport journalier
# ============================================================

def generate_daily_report() -> dict:
    """
    Génère un rapport journalier à destination des aidants et professionnels.
    Compile les données des journaux d'humeur et d'alerte locale.

    Returns:
        dict: Rapport synthétique de la journée
    """
    today = datetime.now().strftime("%Y-%m-%d")

    rapport = {
        "date": today,
        "genere_a": datetime.now().strftime("%H:%M"),
        "humeurs_du_jour": [],
        "alertes_du_jour": [],
        "resume": "",
        "status": "success"
    }

    # Lecture journal humeur
    mood_file = Path("./mood_journal.json")
    if mood_file.exists():
        try:
            with open(mood_file, "r") as f:
                journal = json.load(f)
            rapport["humeurs_du_jour"] = [
                e for e in journal if e.get("date") == today
            ]
        except Exception:
            pass

    # Lecture alertes
    alerts_file = Path("./alerts_log.json")
    if alerts_file.exists():
        try:
            with open(alerts_file, "r") as f:
                alerts = json.load(f)
            rapport["alertes_du_jour"] = [
                a for a in alerts if a.get("timestamp", "").startswith(today)
            ]
        except Exception:
            pass

    # Résumé textuel
    nb_humeurs = len(rapport["humeurs_du_jour"])
    nb_alertes = len(rapport["alertes_du_jour"])

    if nb_humeurs == 0:
        resume = f"Rapport du {today} : Aucune donnée d'humeur collectée."
    else:
        humeurs_types = [h["humeur"] for h in rapport["humeurs_du_jour"]]
        resume = (
            f"Rapport du {today} : {nb_humeurs} interactions enregistrées. "
            f"États émotionnels : {', '.join(set(humeurs_types))}. "
            f"Alertes : {nb_alertes}."
        )

    rapport["resume"] = resume
    return rapport


# ============================================================
# Outil 6 : Jeu de rappel de noms
# ============================================================

def family_recognition_game() -> dict:
    """
    Propose un jeu doux de reconnaissance basé sur les proches du patient.
    Utilise les informations du profil patient (non-confrontationnel).

    Returns:
        dict: Jeu de reconnaissance avec photos et noms (texte)
    """
    profile_path = os.getenv("PATIENT_PROFILE_PATH", "./patient_profile.json")
    try:
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = json.load(f)

        souvenirs = profile.get("souvenirs_importants", [])
        patient_name = profile.get("patient", {}).get("prenom", "")

        if not souvenirs:
            return {
                "status": "pas_de_donnees",
                "message": "Ajoutez des informations sur la famille dans le profil patient."
            }

        souvenir_choisi = random.choice(souvenirs)

        return {
            "exercice": "retrospection_positive",
            "souvenir": souvenir_choisi,
            "question_douce": f"Parlez-moi de ce souvenir, {patient_name}.",
            "objectif": "Stimuler la mémoire autobiographique positive",
            "instructions_agent": (
                "Ne jamais corriger si le patient confond des détails. "
                "Encourager le récit, valoriser chaque souvenir."
            ),
            "status": "success"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
