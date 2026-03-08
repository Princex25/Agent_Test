# 🧠 Cognitive Companion — Agent IA pour Alzheimer

Agent IA multi-modulaire conçu pour accompagner les patients Alzheimer et soutenir leurs aidants.
Architecture **100% gratuite** basée sur Google ADK + LiteLLM + OpenRouter (modèles gratuits) + faster-whisper + piper-tts.

## Architecture des Modules

```
cognitive_companion/
├── cognitive_companion_agent/           # Package principal ADK
│   ├── __init__.py
│   ├── agent.py                         # Orchestrateur principal (root_agent)
│   └── sub_agents/
│       ├── module_a/                    # Module A : Communication Émotionnelle
│       │   ├── __init__.py
│       │   ├── agent.py                 # Agent Module A
│       │   └── tools.py                 # Outils STT/TTS/Mémoire affective
│       └── module_b/                    # Module B : Support Cognitif & Orientation
│           ├── __init__.py
│           ├── agent.py                 # Agent Module B
│           └── tools.py                 # Outils orientation, rappels, jeux mémoire
├── main.py                              # Point d'entrée (CLI interactif)
├── utils.py                             # Utilitaires session & affichage
├── voice_io.py                          # STT (faster-whisper) + TTS (piper)
├── .env.example                         # Variables d'environnement
├── requirements.txt                     # Dépendances
└── README.md                            # Ce fichier
```

## Stack Technologique (100% Gratuit)

| Composant | Technologie | Coût |
|-----------|-------------|------|
| Orchestrateur | Google ADK (LiteLLM) | Gratuit |
| Module A (LLM) | `deepseek/deepseek-chat-v3-0324:free` via OpenRouter | Gratuit |
| Module B (LLM) | `mistralai/mistral-small-3.1-24b-instruct:free` via OpenRouter | Gratuit |
| STT (parole→texte) | `faster-whisper` (local, modèle `small`) | Gratuit |
| TTS (texte→parole) | `piper-tts` (local, voix française) | Gratuit |
| Sessions | ADK `InMemorySessionService` | Gratuit |
| Mémoire | JSON local (profil patient) | Gratuit |

## Installation

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Configurer les clés API
copy .env.example .env
# Éditer .env et ajouter votre clé OpenRouter (GRATUIT sur https://openrouter.ai)

# 4. Lancer l'agent
python main.py
```

## Lancement Interface Web ADK

```bash
# Depuis le dossier cognitive_companion/
adk web
# Ouvrir http://localhost:8000
```

## Modules

### Module A — Communication Émotionnelle
- Conversation naturelle et empathique adaptée aux patients Alzheimer
- Détection du ton émotionnel (anxiété, confusion, joie)
- Rappels doux et réassurance constante
- Narration de souvenirs et histoires personnelles
- Interface vocale (STT + TTS local)

### Module B — Support Cognitif & Orientation
- Orientation temporo-spatiale (date, heure, lieu)
- Exercices de mémoire adaptés (jeux de chiffres, couleurs, noms)
- Rappels de médicaments et activités
- Détection de détresse et escalade vers aidant
- Génération de rapports pour les professionnels de santé
