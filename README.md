# 🏋️ Coach IA – Assistant de Coaching Sportif avec LLM

Un assistant de coaching sportif alimenté par une **Intelligence Artificielle** (Mistral AI) qui :
- Analyse vos ressentis d'entraînement
- Détecte les signaux faibles (douleur, démotivation, surmenage)
- Adapte son discours en function de votre contexte
- Persiste vos séances en base de données pour détecter des patterns sur le temps

---

## 📋 Table des matières

- [Projet](#projet)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Configuration](#configuration)
- [Utilisation](#utilisation)
- [Architecture](#architecture)
- [Fonctionnalités principales](#fonctionnalités-principales)
- [Structure du projet](#structure-du-projet)

---

## 🎯 Projet

**Objectif pédagogique** : Construire étape par étape une chaîne LLM complète avec :

1. **Étape 1** : Premier appel LLM (validation de la clé)
2. **Étape 2** : Sortie structurée avec Pydantic
3. **Étape 3** : Analyse de ressenti et détection de signaux faibles
4. **Étape 4** : Persister les séances avec SQLite
5. **Étape 5** : Graphe LangGraph linéaire (pipeline simple)
6. **Étape 6** : Routage conditionnel (4 tons de coaching selon le contexte)

---

## 📦 Prérequis

- **Python 3.10+**
- **pip** (gestionnaire de paquets Python)
- **Clé API Mistral AI** (gratuite sur [console.mistral.ai](https://console.mistral.ai))

---

## 🚀 Installation

### 1. Cloner le projet

```bash
git clone https://github.com/DzmitryiKorjik/LLM.git
cd TP_Coach_IA_complet/TP
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
# Sur Windows
.venv\Scripts\activate
# Sur macOS/Linux
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

Les principalesdépendances sont :
- `langchain` – Chaînes et prompts réutilisables
- `langchain-mistralai` – Intégration Mistral
- `langgraph` – Graphes d'états avec routage conditionnel
- `pydantic` – Validation et structures de données
- `python-dotenv` – Gestion des variables d'environnement

---

## ⚙️ Configuration

### Ajouter votre clé API Mistral

**Option 1 : Fichier `.env` (recommandé, sécurisé)**

Créez un fichier `.env` à la racine du projet :

```env
MISTRAL_API_KEY=votre_clé_ici
```

Le fichier `.env` est ignoré par Git (voir `.gitignore`), vos secrets restent protégés.

**Option 2 : Variable d'environnement système**

```bash
# Windows PowerShell
$env:MISTRAL_API_KEY = "votre_clé_ici"

# macOS/Linux
export MISTRAL_API_KEY="votre_clé_ici"
```

**Option 3 : Interaction directe**

Le script vous demande votre clé au lancement si elle n'est pas trouvée.

---

## 🎮 Utilisation

### Lancer le coach

```bash
python main.py
```

Le script va :
1. Valider la clé API
2. Exécuter toutes les étapes de manière séquentielle
3. Tester le graphe complet avec 4 utilisateurs fictifs
4. Afficher les messages de coaching générés
5. Sauvegarder les séances dans `coach.db`

### Exemple de sortie

```
============================================================================
Clé chargée
Message chaleureux à un débutant : Bravo d'avoir commencé ! C'est le plus dur... 🎉
============================================================================
[historique] 2 séance(s) trouvée(s)
[analyse] sentiment=negatif, signaux=['fatigue_excessive']
[doux] Vous faites le plus important en continuant... C'est une force ! 💪
```

---

## 🏗️ Architecture

### Flux de données

```
Entrée utilisateur (sport, durée, ressenti)
        ↓
[1] Récupérer historique SQLite
        ↓
[2] Analyser ressenti (LLM + Pydantic)
        ↓
[3] Détecter signaux faibles
        ↓
[4] Routage conditionnel
        ├─→ Douleur ? → TON "ALERTE"
        ├─→ 1ère séance ? → TON "CHALEUREUX"
        ├─→ 3+ séances négatives ? → TON "DOUX"
        └─→ Sinon ? → TON "MOTIVANT"
        ↓
[5] Générer message personnalisé (LLM)
        ↓
[6] Sauvegarder en base SQLite
        ↓
Afficher réponse utilisateur
```

### Graphe LangGraph (v2 avec routage)

```mermaid
graph TB
    START --> recuperer_historique
    recuperer_historique --> analyser
    analyser --> |douleur?| generer_alerte
    analyser --> |première fois?| generer_chaleureux
    analyser --> |3+ négatif?| generer_doux
    analyser --> |sinon| generer_motivant
    generer_alerte --> sauvegarder
    generer_chaleureux --> sauvegarder
    generer_doux --> sauvegarder
    generer_motivant --> sauvegarder
    sauvegarder --> END
```

---

## ✨ Fonctionnalités principales

### 1. Analyse de ressenti

Le LLM détecte automatiquement :
- **Sentiment** : positif, neutre, négatif
- **Intensité perçue** : 1-10
- **Signaux faibles** :
  - 🚨 `douleur_physique` → alerte médicale
  - 😴 `fatigue_excessive` → surmenage
  - 😞 `demotivation` → découragement
  - 📉 `comparaison_negative` → auto-dévalorisation
  - 💪 `intensite_subjective_haute` → effort ressenti > réalité

### 2. Quatre tons adapt atifs

| Ton | Cas d'activation | Approche |
|-----|-----------------|----------|
| **ALERTE** | Douleur physique | Repos, consulter un pro, sécurité d'abord |
| **CHALEUREUX** | Première séance | Félicitation, bienveillance, pas de pression |
| **DOUX** | 3+ séances négatives | Valoriser régularité, ralentir si besoin |
| **MOTIVANT** | Sportif régulier | Énergie, progression, petit défi |

### 3. Mémoire utilisateur (SQLite)

- ✅ Historique : les N dernières séances
- ✅ Patterns : détection de démotivation chronique
- ✅ Persistance : portabilité (1 fichier `.db`)

---

## 📁 Structure du projet

```
TP/
├── main.py                  # Point d'entrée (6 étapes)
├── bdd.py                   # Couche SQLite
├── coach.db                 # Base de données (créée automatiquement)
├── requirements.txt         # Dépendances Python
├── .env                     # Variables d'environnement (à créer)
├── .gitignore              # Fichiers ignorés par Git
└── README.md               # Ce fichier
```

### main.py

Contient les 6 étapes pédagogiques :
- `llm` : Instance ChatMistralAI
- `chaine`, `chaine_structuree` : Pipelines LCEL
- `chaine_analyse` : Analyse de ressenti
- `graphe_v1` : Pipeline linéaire simple
- `graphe_v2` : Routage conditionnel avancé
- Tests avec 4 utilisateurs fictifs

### bdd.py

Gestion SQLite :
- `init_db()` : Initialisation
- `enregistrer_seance()` : Sauvegarder
- `historique_utilisateur()` : Récupérer
- `compter_seances()` : Stats

Table `seances` :
```sql
CREATE TABLE seances (
    id INTEGER PRIMARY KEY,
    user_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    duree_min INTEGER NOT NULL,
    ressenti TEXT NOT NULL,
    sentiment TEXT,
    signaux_faibles TEXT (JSON),
    ton_utilise TEXT,
    message_genere TEXT,
    created_at TEXT ISO 8601
)
```

---

## 🔗 Concepts clés

### LCEL (LangChain Expression Language)

```python
# Chaîne simple
reponse = (prompt | llm | parser).invoke(data)
```

### Pydantic (Validation structurée)

```python
class ReponseCoach(BaseModel):
    message: str
    ton: Literal["chaleureux", "motivant", "doux", "alerte"]
    encouragement_principal: str
```

### LangGraph (Routage conditionnel)

```python
builder.add_conditional_edges(
    "analyser",
    router_selon_contexte,  # Fonction de routage
    {
        "douleur": "generer_alerte",
        "normal": "generer_motivant"
    }
)
```

---

## 🛠️ Dépannage

### Erreur : "Clé manquante"
→ Vérifiez que `MISTRAL_API_KEY` est défini dans `.env` ou en variable d'environnement

### Erreur : "Module not found"
→ Vérifiez que vous avez activé l'environnement virtuel et installé les dépendances
```bash
pip install -r requirements.txt
```

### Erreur : "Connexion refusée"
→ Vérifiez votre connexion Internet et que la clé API est valide

---

## 📚 Ressources

- [LangChain Documentation](https://python.langchain.com/)
- [LangGraph GitHub](https://github.com/langchain-ai/langgraph)
- [Mistral AI Documentation](https://docs.mistral.ai/)
- [Pydantic V2](https://docs.pydantic.dev/)

---

## 👨‍💻 Auteur

Projet réalisé comme TP d'IA coachante à **EPSI**.

---

## 📝 Licence

Ce projet est à usage éducatif.

---

**🚀 Prêt à lancer votre coach IA ? Installez les dépendances et lancez `python main.py` !**

