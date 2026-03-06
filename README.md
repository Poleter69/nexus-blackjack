# NEXUS BLACKJACK — AI Psychology Engine

Blackjack with a built-in AI that reads your psychology in real time.

## Features

- **Human vs AI** — Play against NEXUS-7 which profiles your behavior live
- **AI vs AI** — Run fast simulations (up to 2000 games) to train the model
- **Tilt Detector** — AI knows when you're on tilt and exploits it
- **Risk Profiler** — Tracks your betting patterns and risk tolerance
- **Hot Hand Fallacy** — Detects if you believe in winning streaks
- **Psych Report** — Full behavioral breakdown after your session
- **Adaptive Learning** — AI updates its weights after every game

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the server

```bash
python app.py
```

### 3. Open in browser

```
http://localhost:5000
```

## File Structure

```
blackjack/
├── app.py              # Flask backend + AI psychology engine
├── requirements.txt    # Python dependencies
├── training_data.json  # Auto-generated — game history
├── ai_model.pkl        # Auto-generated — saved AI weights
├── README.md
└── templates/
    └── index.html      # Cyberpunk frontend
```

## How the AI Learns

1. Every game result is saved to `training_data.json`
2. After each round NEXUS-7 checks its last 50 games
3. If win rate < 45% it raises hit threshold (plays safer)
4. If win rate > 55% it lowers hit threshold (plays aggressive)
5. Tilt and hot hand exploit weights adjust based on how well they work
6. Run AI vs AI simulations to speed up training massively

## Psychology Models

| Model | What it detects | How AI exploits it |
|-------|----------------|-------------------|
| Tilt Detector | 3+ consecutive losses | Bets higher, plays more aggressively |
| Risk Profiler | Bet variance over last 5 rounds | Adjusts aggression to match your risk |
| Hot Hand Fallacy | 3+ consecutive wins | Expects you to overbid, stays conservative |
