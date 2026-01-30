# Autonomous AI Research Agent (Offline)

An autonomous AI research agent that plans, executes, evaluates, and critiques
machine learning experiments using a fully local LLM (Mistral via Ollama).

This system can:
- Decompose research questions
- Run real ML experiments (SGD vs Adam)
- Compare results automatically
- Provide self-critique like a peer reviewer
- Run fully offline (no API keys, no cloud)

---

## 🚀 Features
- Local LLM-powered planning (Ollama + Mistral)
- Autonomous experiment execution
- Optimizer comparison (SGD vs Adam)
- Self-critique and analysis
- Modular agent architecture

---

## 🧠 Architecture
Planner → Executor → Critic → Analysis Loop

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/your-username/autonomous-research-agent.git
cd autonomous-research-agent
