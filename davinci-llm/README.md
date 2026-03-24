# DaVinci 🧠  
## A Hybrid, System-First AI Assistant Platform

DaVinci is a long-term engineering project focused on building a dependable, extensible personal AI assistant through disciplined system design — not demos, not shortcuts, and not personality fine-tuning.

The project began with a transformer trained from scratch and has evolved into a hybrid assistant architecture combining:

- A high-quality open-weight foundation model (via llama.cpp)
- Deterministic intent routing
- Structured persistent memory
- A controlled runtime execution layer
- Post-generation response shaping

DaVinci is not an experiment in language modeling.  
It is an experiment in assistant system design.

---

# 🎯 Vision

The goal is not to build the biggest model.

The goal is to build a reliable assistant system that:

- Behaves predictably  
- Remains debuggable  
- Scales safely  
- Evolves incrementally  
- Maintains full runtime control  

Language fluency alone does not create an assistant.  
Structure does.

---

# 🧠 Core Philosophy

DaVinci follows a systems-first approach:

- Intelligence is layered, not monolithic
- Language generation is separate from logic
- Deterministic handling is preferred where correctness matters
- Memory is structured, not conversational guessing
- The model is a tool — not the product

This separation prevents fragile behavior and keeps the system expandable.

---

# 🏗️ Current Architecture (Live System)

```
User Input
   ↓
Intent Router (deterministic, rule-based)
   ↓
 ┌──────────────────────────┐
 │     Action Handlers      │
 │  (calendar / notes etc.) │
 └──────────────────────────┘
              OR
 ┌──────────────────────────┐
 │       Memory Layer       │
 │  - Declarative detection │
 │  - Confirmation logic    │
 │  - JSON persistence      │
 │  - Deterministic lookup  │
 └──────────────────────────┘
              OR
 ┌──────────────────────────┐
 │      LLM Runtime Layer   │
 │      (llama.cpp CLI)     │
 └──────────────────────────┘
              ↓
 ┌──────────────────────────┐
 │     Response Shaper      │
 │   (cleanup + control)    │
 └──────────────────────────┘
              ↓
        DaVinci Output
```

---

# 🧠 Persistent Memory System

DaVinci includes a structured JSON-based memory system.

### Capabilities

- Declarative statement detection
- Parameter extraction
- Explicit confirmation before storage
- Persistent JSON storage
- Deterministic fact answering
- Memory inspection commands
- Controlled context injection

### Critical Design Decision

Stored facts are answered **without invoking the model**.

Example:

```
User: I live in Delhi
User: yes
User: Where do I live?
→ Answered directly from memory JSON
→ No LLM call
```

This prevents hallucination and ensures correctness.

Memory belongs to the assistant system — not the model.

---

# ⚙️ Runtime Layer (Stabilized)

The llama.cpp CLI integration is fully stabilized.

### Guarantees

- Fully local execution
- No server hosting
- No interactive fallback mode
- No ASCII banner leakage
- Clean stdout extraction
- Subprocess isolation
- Timeout handling
- Windows-compatible

The interface is controlled and deterministic.

---

# 🧩 Foundation Model Strategy

DaVinci uses a quantized open-weight model via llama.cpp.

Why:

- Rebuilding language knowledge from scratch is impractical
- Open weights allow full local control
- Quantization enables consumer GPU deployment
- Architecture remains model-agnostic

The scratch-built transformer remains in the repository for research and validation purposes.

---

# 📂 Project Structure (Current)

```
davinci_llm_project/
│
├── inference/
│   ├── intent_router.py
│   ├── user_statement_classifier.py
│   └── parameter_extractor.py
│
├── runtime/
│   ├── llm_engine.py
│   ├── response_shaper.py
│   ├── context_manager.py
│   └── confirmation_handler.py
│
├── model/                  # Scratch transformer (R&D)
├── training/
├── tokenizer/
├── foundation/models/      # Local GGUF models (not versioned)
├── memory/                 # Persistent JSON storage
├── utils/
├── data/
├── main.py
└── README.md
```

---

# ✅ What Is Working

### Runtime

- Stable CLI execution
- Clean output filtering
- No console corruption
- GPU offloading verified
- Timeout protection working

### Assistant Behavior

- Deterministic intent routing
- Confirmation-based memory storage
- Direct memory answering
- Controlled LLM invocation
- Structured response shaping
- Identity consistency enforcement

---

# 🗺️ Development Roadmap

DaVinci follows phased architectural expansion.

---

## ✅ Phase 1 — Architectural Foundation (Completed)

- Scratch-built transformer research
- Tokenizer training pipeline
- llama.cpp CLI integration
- Deterministic intent router
- Stable subprocess runtime
- Structured persistent memory
- Response shaping layer
- Output filtering & cleanup

Architecture stabilized.

---

## 🟢 Phase 2 — Intelligence Expansion (Current Phase)

- LLM-assisted intent classification
- Advanced parameter extraction
- Conversation summarization
- Memory priority scoring
- Conflict resolution logic
- Context prioritization strategies

Goal: Expand intelligence without sacrificing determinism.

---

## 🔵 Phase 3 — Knowledge & Reasoning (Planned)

- Retrieval-augmented generation (RAG)
- Tool-aware reasoning
- Multi-step task handling
- Context compression strategies

---

## 🟣 Phase 4 — Identity & UX (Planned)

- Locked conversational contract
- Personality consistency layer
- Behavioral policy enforcement
- Human-centric response shaping

---

# 📌 Project Status

Architecture: Stable  
Runtime: Verified  
Memory Layer: Functional  
Foundation Model Strategy: Locked  
Assistant Core: Expanding  
Timeline: On track  

---

# 🚀 How to Run

Activate environment:

```
conda activate davinci_llm
```

Run DaVinci:

```
python main.py
```

Exit:

```
exit
```

---

# 🧾 Final Note

DaVinci is not trying to replace foundation models.

It is building something models alone cannot provide:

A dependable assistant system with structured memory, deterministic correctness, and controlled behavior.

This repository documents that journey.