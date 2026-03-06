from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
import random
import json
import os
import pickle
import re
import time
from datetime import datetime
from collections import defaultdict

app = Flask(__name__)
CORS(app, origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","))
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-this-in-production")

DATA_FILE  = "training_data.json"
MODEL_FILE = "ai_model.pkl"

# ── RATE LIMITING ─────────────────────────────────────────────────────────────
_rate_store = defaultdict(list)

def rate_limit(key, max_calls=30, window=60):
    """Returns True if request should be blocked."""
    now = time.time()
    calls = [t for t in _rate_store[key] if now - t < window]
    _rate_store[key] = calls
    if len(calls) >= max_calls:
        return True
    _rate_store[key].append(now)
    return False

# ── SESSION CLEANUP ───────────────────────────────────────────────────────────
_last_cleanup = time.time()

def cleanup_sessions():
    global _last_cleanup
    now = time.time()
    if now - _last_cleanup < 300: return   # only run every 5 min
    _last_cleanup = now
    cutoff = now - 3600                     # remove sessions older than 1 hour
    dead = [k for k,v in sessions.items()
            if datetime.fromisoformat(v.get("started","2000-01-01")).timestamp() < cutoff]
    for k in dead: del sessions[k]

# ── INPUT SANITIZATION ────────────────────────────────────────────────────────
def sanitize_name(name):
    name = re.sub(r'[<>"\'/;`]', '', str(name))
    return name.strip()[:20] or "Player"

# ── CARD ENGINE ───────────────────────────────────────────────────────────────

SUITS = ["♠", "♥", "♦", "♣"]
RANKS = ["2","3","4","5","6","7","8","9","10","J","Q","K","A"]

def card_value(rank):
    if rank in ["J","Q","K"]: return 10
    if rank == "A": return 11
    return int(rank)

def hand_total(hand):
    total = sum(card_value(c["rank"]) for c in hand)
    aces  = sum(1 for c in hand if c["rank"] == "A")
    while total > 21 and aces:
        total -= 10; aces -= 1
    return total

def make_deck():
    deck = [{"rank": r, "suit": s} for r in RANKS for s in SUITS]
    random.shuffle(deck)
    return deck

def deal_card(deck): return deck.pop()

# ── PSYCHOLOGY ENGINE ─────────────────────────────────────────────────────────

class PsychologyModel:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history            = []
        self.bets               = []
        self.consecutive_losses = 0
        self.consecutive_wins   = 0
        self.total_wins         = 0
        self.total_losses       = 0
        self.tilt_level         = 0
        self.risk_score         = 50
        self.hot_hand_belief    = 0
        self.peak_chips         = 1000
        self.lowest_chips       = 1000
        self.biggest_loss_run   = 0
        self.tilt_timeline      = []
        self.bet_timeline       = []
        self.decision_timeline  = []

    def record_round(self, won, bet, total, busted, chips_after):
        self.history.append({"won": won, "bet": bet, "total": total,
                              "busted": busted, "chips": chips_after,
                              "ts": datetime.now().isoformat()})
        self.bets.append(bet)
        if chips_after > self.peak_chips:   self.peak_chips   = chips_after
        if chips_after < self.lowest_chips: self.lowest_chips = chips_after

        if won:
            self.consecutive_wins  += 1; self.consecutive_losses = 0
            self.total_wins        += 1
            self.tilt_level         = max(0, self.tilt_level - 15)
        else:
            self.consecutive_losses += 1; self.consecutive_wins = 0
            self.total_losses       += 1
            self.tilt_level          = min(100, self.tilt_level + 25)
            if self.consecutive_losses > self.biggest_loss_run:
                self.biggest_loss_run = self.consecutive_losses

        if self.consecutive_wins  >= 3: self.hot_hand_belief = min(100, self.hot_hand_belief + 20)
        elif self.consecutive_losses >= 2: self.hot_hand_belief = max(0, self.hot_hand_belief - 10)

        if len(self.bets) >= 3:
            avg = sum(self.bets) / len(self.bets)
            var = sum((b - avg)**2 for b in self.bets[-5:]) / min(5, len(self.bets))
            self.risk_score = min(100, int(var / 10 + (50 if busted else 40)))

        self.tilt_timeline.append(self.tilt_level)
        self.bet_timeline.append(bet)
        quality = 100
        if busted:       quality = max(10, 100 - (total - 21) * 20)
        elif total < 12: quality = 60
        elif total >= 17: quality = 90
        self.decision_timeline.append(quality)

    def get_profile(self):
        total    = self.total_wins + self.total_losses
        win_rate = round(self.total_wins / total * 100, 1) if total else 0

        tilt_label = ("Ice Cold" if self.tilt_level < 20 else
                      "Composed" if self.tilt_level < 45 else
                      "Heating Up" if self.tilt_level < 65 else
                      "Tilting" if self.tilt_level < 85 else "FULL TILT")

        risk_label = ("Ultra Conservative" if self.risk_score < 25 else
                      "Calculated" if self.risk_score < 50 else
                      "Risk Taker" if self.risk_score < 75 else "Degenerate Gambler")

        hh_label = ("Grounded" if self.hot_hand_belief < 30 else
                    "Streak Chaser" if self.hot_hand_belief < 60 else "Fully Deluded")

        insights = []
        if self.tilt_level > 60:
            insights.append("You're tilting — betting bigger after losses trying to chase them back.")
        if self.hot_hand_belief > 60:
            insights.append("You believe in hot streaks — dangerous in a game of pure probability.")
        if self.consecutive_losses >= 3:
            insights.append(f"You've lost {self.consecutive_losses} in a row. The AI is exploiting this now.")
        if self.risk_score > 70:
            insights.append("Your bet variance is high — you're erratic under pressure.")
        if not insights:
            insights.append("You're playing rationally. The AI has less to exploit right now.")

        warning = ("critical" if self.tilt_level >= 80 or self.consecutive_losses >= 4 else
                   "caution"  if self.tilt_level >= 50 or self.consecutive_losses >= 2 else "ok")

        return {
            "tilt_level": self.tilt_level, "tilt_label": tilt_label,
            "risk_score": self.risk_score, "risk_label": risk_label,
            "hot_hand_belief": self.hot_hand_belief, "hot_hand_label": hh_label,
            "win_rate": win_rate,
            "total_wins": self.total_wins, "total_losses": self.total_losses,
            "consecutive_losses": self.consecutive_losses,
            "consecutive_wins":   self.consecutive_wins,
            "insights": insights, "warning": warning,
            "peak_chips": self.peak_chips, "lowest_chips": self.lowest_chips,
        }

    def generate_story(self, player_name):
        n = len(self.history)
        if n == 0: return {"headline": "No data", "paragraphs": []}

        inflection = next((i+1 for i,t in enumerate(self.tilt_timeline) if t > 50), 0)
        max_bet      = max(self.bets) if self.bets else 0
        max_bet_rnd  = self.bets.index(max_bet) + 1 if self.bets else 0
        early_avg    = round(sum(self.bets[:3])/3, 0)  if len(self.bets) >= 3 else (self.bets[0] if self.bets else 0)
        late_avg     = round(sum(self.bets[-3:])/3, 0) if len(self.bets) >= 3 else early_avg
        bet_increase = round((late_avg - early_avg) / max(early_avg, 1) * 100, 0)
        avg_quality  = round(sum(self.decision_timeline)/len(self.decision_timeline), 0) if self.decision_timeline else 0

        paragraphs = [
            {"phase": "THE BEGINNING", "color": "#00fff7",
             "text": f"You sat down as {player_name} with 1,000 chips and a plan. "
                     "The first few rounds felt good — the cards were falling, the game was exciting. "
                     "You were in control. That feeling? That's exactly what gambling is designed to give you."},
        ]

        if inflection > 0:
            paragraphs.append({"phase": "THE TURN", "color": "#ffe000",
                "text": f"Around round {inflection}, something shifted. You took a loss — maybe two. "
                        "Your tilt level crossed 50. You didn't notice. Nobody ever does. "
                        "Your next bet was bigger. Not because the odds changed. "
                        "Because you felt like you were 'owed' a win."})

        bet_text = (f"Your average bet started at {int(early_avg)} chips and rose to {int(late_avg)} "
                    f"— a {int(bet_increase)}% increase. "
                    f"Your biggest single bet was {max_bet} chips on round {max_bet_rnd}. "
                    "The AI saw every single one of these patterns and adjusted accordingly."
                    if bet_increase > 20 else
                    f"Your bets stayed relatively controlled at around {int(early_avg)} chips. "
                    "But the house edge doesn't care about discipline — it just needs time.")
        paragraphs.append({"phase": "THE CHASE", "color": "#ff8c00", "text": bet_text})

        paragraphs.append({"phase": "THE PSYCHOLOGY", "color": "#ff2d78",
            "text": f"You finished with a decision quality score of {avg_quality}/100. "
                    f"Your worst streak was {self.biggest_loss_run} consecutive losses. "
                    "Each one made the next bet feel more urgent. "
                    "That urgency — that feeling that a win is 'coming' — is called the Gambler's Fallacy. "
                    "The cards have no memory. The next hand is always 50/50. Always."})

        paragraphs.append({"phase": "THE REALITY", "color": "#ff2d55",
            "text": f"You played {n} rounds and ended with 0 chips. "
                    f"Your peak was {self.peak_chips} chips — you were up at some point. You kept playing. "
                    "Real gambling addiction works exactly like this, "
                    "except the chips are rent money, tuition, savings. "
                    "The game is the same. The stakes are not."})

        return {
            "headline": f"{player_name.upper()}, THIS IS WHAT HAPPENED TO YOU",
            "rounds": n,
            "win_rate": round(self.total_wins/n*100, 1) if n else 0,
            "biggest_loss_run": self.biggest_loss_run,
            "peak_chips": self.peak_chips,
            "avg_quality": avg_quality,
            "tilt_timeline":     self.tilt_timeline,
            "bet_timeline":      self.bet_timeline,
            "decision_timeline": self.decision_timeline,
            "paragraphs":        paragraphs,
        }

# ── BALANCED AI ───────────────────────────────────────────────────────────────

class BalancedAI:
    def __init__(self):
        self.weights        = self._load_weights()
        self.recent_results = []

    def _load_weights(self):
        if os.path.exists(MODEL_FILE):
            try:
                with open(MODEL_FILE,"rb") as f: return pickle.load(f)
            except: pass
        return {"hit_threshold": 16.0, "tilt_exploit": 0.3, "hot_hand_exploit": 0.2}

    def save_weights(self):
        with open(MODEL_FILE,"wb") as f: pickle.dump(self.weights, f)

    def _recent_wr(self):
        return sum(self.recent_results)/len(self.recent_results) if self.recent_results else 0.5

    def should_hit(self, hand, dealer_up, psych, round_num):
        total     = hand_total(hand)
        threshold = self.weights["hit_threshold"]  # baseline ~16

        # Basic strategy: hit more when dealer shows strong card
        if dealer_up:
            dv = card_value(dealer_up["rank"])
            if dv >= 7:   threshold = 17   # dealer strong — be aggressive
            elif dv <= 6: threshold = 13   # dealer weak — stand earlier (let dealer bust)

        # First 5 rounds: pure basic strategy, no exploitation
        if round_num <= 5:
            return total < threshold

        # If AI is winning WAY too much recently, back off slightly
        # but never go above 18 — still need house edge
        rwr = self._recent_wr()
        if rwr > 0.70:   threshold = min(18, threshold + 1)
        elif rwr < 0.35: threshold = max(15, threshold - 1)

        # Psychology exploitation — only after round 5
        if psych and psych.tilt_level > 60:
            threshold = max(14, threshold - self.weights["tilt_exploit"])
        if psych and psych.hot_hand_belief > 60:
            threshold = max(15, threshold - self.weights["hot_hand_exploit"])

        return total < threshold

    def record_result(self, ai_won):
        self.recent_results.append(1 if ai_won else 0)
        if len(self.recent_results) > 10: self.recent_results.pop(0)

    def train(self, game_results):
        recent = [r for r in game_results[-50:] if "ai_won" in r]
        if len(recent) < 10: return
        wr = sum(1 for r in recent if r["ai_won"])/len(recent)
        if wr < 0.42: self.weights["hit_threshold"] = min(17, self.weights["hit_threshold"]+0.3)
        elif wr > 0.58: self.weights["hit_threshold"] = max(14, self.weights["hit_threshold"]-0.3)
        tg = [r for r in recent if r.get("opponent_tilted")]
        if len(tg) >= 5:
            twr = sum(1 for r in tg if r["ai_won"])/len(tg)
            if twr > 0.65: self.weights["tilt_exploit"] = min(0.7, self.weights["tilt_exploit"]+0.03)
            elif twr < 0.45: self.weights["tilt_exploit"] = max(0.1, self.weights["tilt_exploit"]-0.03)
        self.save_weights()

# ── STATE ─────────────────────────────────────────────────────────────────────

sessions = {}
nexus     = BalancedAI()

def load_td():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f: return json.load(f)
    return []

def save_td(data):
    with open(DATA_FILE,"w") as f: json.dump(data[-3000:], f)

# ── ROUTES ────────────────────────────────────────────────────────────────────

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/start", methods=["POST"])
def start_session():
    ip = request.remote_addr
    if rate_limit(f"start:{ip}", max_calls=20, window=60):
        return jsonify({"error":"Too many requests"}), 429
    data = request.json or {}
    sid  = re.sub(r'[^a-zA-Z0-9_]', '', data.get("session_id","default"))[:32]
    name = sanitize_name(data.get("name","Player"))
    cleanup_sessions()
    sessions[sid] = {"psych": PsychologyModel(), "round_num": 0,
                     "chips": 1000, "name": name,
                     "started": datetime.now().isoformat()}
    return jsonify({"ok": True, "chips": 1000, "name": name})

@app.route("/api/new_game", methods=["POST"])
def new_game():
    ip  = request.remote_addr
    if rate_limit(f"game:{ip}", max_calls=60, window=60):
        return jsonify({"error":"Too many requests"}), 429
    data = request.json or {}
    sid  = re.sub(r'[^a-zA-Z0-9_]', '', data.get("session_id","default"))[:32]
    bet  = max(10, min(int(data.get("bet", 100)), 1000))
    if sid not in sessions:
        sessions[sid] = {"psych": PsychologyModel(), "round_num": 0,
                         "chips": 1000, "name": "Player",
                         "started": datetime.now().isoformat()}
    s = sessions[sid]
    if bet > s["chips"]: bet = s["chips"]
    deck = make_deck()
    ph = [deal_card(deck), deal_card(deck)]
    ah = [deal_card(deck), deal_card(deck)]
    dh = [deal_card(deck), deal_card(deck)]
    s["round_num"] += 1
    s["current"] = {"deck": deck, "player_hand": ph, "ai_hand": ah,
                    "dealer_hand": dh, "bet": bet, "resolved": False}
    return jsonify({
        "player_hand": ph, "ai_hand": [ah[0],{"rank":"?","suit":"?"}],
        "dealer_hand": [dh[0],{"rank":"?","suit":"?"}],
        "player_total": hand_total(ph), "bet": bet,
        "chips": s["chips"], "round": s["round_num"],
        "psych": s["psych"].get_profile(), "status": "playing"
    })

@app.route("/api/action", methods=["POST"])
def action():
    ip   = request.remote_addr
    if rate_limit(f"action:{ip}", max_calls=120, window=60):
        return jsonify({"error":"Too many requests"}), 429
    data = request.json or {}
    sid  = re.sub(r'[^a-zA-Z0-9_]', '', data.get("session_id","default"))[:32]
    act  = data.get("action")
    if sid not in sessions or "current" not in sessions[sid]:
        return jsonify({"error":"No game"}), 400
    s = sessions[sid]; g = s["current"]; psych = s["psych"]
    # Prevent double-resolve
    if g.get("resolved"):
        return jsonify({"error":"Round already resolved"}), 400
    if act == "hit":
        g["player_hand"].append(deal_card(g["deck"]))
        total = hand_total(g["player_hand"])
        if total > 21: return _resolve(sid)
        return jsonify({"player_hand": g["player_hand"], "player_total": total,
                        "psych": psych.get_profile(), "status": "playing"})
    elif act == "stand": return _resolve(sid)
    return jsonify({"error":"Unknown action"}), 400

def _resolve(sid):
    s = sessions[sid]; g = s["current"]; psych = s["psych"]; rnd = s["round_num"]
    g["resolved"] = True  # prevent double-resolve
    while nexus.should_hit(g["ai_hand"], g["dealer_hand"][0], psych, rnd):
        g["ai_hand"].append(deal_card(g["deck"]))
        if hand_total(g["ai_hand"]) > 21: break
    while True:
        dt = hand_total(g["dealer_hand"])
        soft = dt == 17 and any(c["rank"] == "A" for c in g["dealer_hand"])
        if dt < 17 or soft: g["dealer_hand"].append(deal_card(g["deck"]))
        else: break

    pt = hand_total(g["player_hand"]); at = hand_total(g["ai_hand"]); dt = hand_total(g["dealer_hand"])
    pb = pt > 21; ab = at > 21; db = dt > 21
    pw = (not pb) and (db or pt > dt)
    aw = (not ab) and (db or at > dt)

    if pw: s["chips"] += g["bet"]
    else:  s["chips"] -= g["bet"]
    s["chips"] = max(0, s["chips"])

    psych.record_round(pw, g["bet"], pt, pb, s["chips"])
    nexus.record_result(aw)

    td = load_td()
    td.append({"player_total":pt,"ai_total":at,"dealer_total":dt,
               "player_won":pw,"ai_won":aw,"opponent_tilted":psych.tilt_level>60,
               "tilt_level":psych.tilt_level,"risk_score":psych.risk_score,
               "hot_hand":psych.hot_hand_belief,"round":rnd,
               "chips":s["chips"],"ts":datetime.now().isoformat()})
    save_td(td); nexus.train(td)

    pr = "WIN" if pw else ("BUST" if pb else "LOSE")
    ar = "WIN" if aw else ("BUST" if ab else "LOSE")
    broke = s["chips"] <= 0
    story = psych.generate_story(s.get("name","Player")) if broke else None

    return jsonify({
        "player_hand":g["player_hand"],"ai_hand":g["ai_hand"],"dealer_hand":g["dealer_hand"],
        "player_total":pt,"ai_total":at,"dealer_total":dt,
        "player_result":pr,"ai_result":ar,"player_won":pw,"ai_won":aw,
        "chips":s["chips"],"psych":psych.get_profile(),
        "ai_weights":nexus.weights,"broke":broke,"story":story,"status":"done"
    })

@app.route("/api/story", methods=["GET"])
def get_story():
    sid = request.args.get("session_id","default")
    if sid not in sessions: return jsonify({"error":"No session"}),400
    s = sessions[sid]
    return jsonify(s["psych"].generate_story(s.get("name","Player")))

@app.route("/api/dashboard", methods=["GET"])
def dashboard():
    sid = request.args.get("session_id","default")
    if sid not in sessions: return jsonify({"rounds":[]})
    psych = sessions[sid]["psych"]; h = psych.history
    if not h: return jsonify({"rounds":[],"summary":{}})
    rounds=[]; rw=0
    for i,r in enumerate(h):
        rw += 1 if r["won"] else 0
        rounds.append({"round":i+1,"won":r["won"],"bet":r["bet"],
                        "total":r["total"],"win_rate":round(rw/(i+1)*100,1),
                        "chips":r["chips"]})
    bets=[r["bet"] for r in h]; avg=sum(bets)/len(bets) if bets else 0
    bal=[h[i] for i in range(1,len(h)) if not h[i-1]["won"]]
    baw=[h[i] for i in range(1,len(h)) if h[i-1]["won"]]
    abl=round(sum(r["bet"] for r in bal)/len(bal),1) if bal else avg
    abw=round(sum(r["bet"] for r in baw)/len(baw),1) if baw else avg
    tr=[r for r,t in zip(h,psych.tilt_timeline) if t>60]
    cr=[r for r,t in zip(h,psych.tilt_timeline) if t<=60]
    twr=round(sum(1 for r in tr if r["won"])/len(tr)*100,1) if tr else 0
    cwr=round(sum(1 for r in cr if r["won"])/len(cr)*100,1) if cr else 0
    return jsonify({
        "rounds":rounds,
        "tilt_timeline":[{"round":i+1,"tilt":t} for i,t in enumerate(psych.tilt_timeline)],
        "bet_timeline":[{"round":i+1,"bet":b,"won":h[i]["won"]} for i,b in enumerate(bets)],
        "decision_quality":[{"round":i+1,"quality":q,"won":h[i]["won"]} for i,q in enumerate(psych.decision_timeline)],
        "summary":{"total_rounds":len(h),"win_rate":round(psych.total_wins/len(h)*100,1),
                   "bust_rate":round(sum(1 for r in h if r["busted"])/len(h)*100,1),
                   "avg_bet":round(avg,1),"avg_bet_after_loss":abl,"avg_bet_after_win":abw,
                   "tilted_win_rate":twr,"calm_win_rate":cwr,
                   "loss_aversion_index":round((abl-abw)/max(avg,1)*100,1),
                   "peak_chips":psych.peak_chips}
    })

@app.route("/api/simulate", methods=["POST"])
def simulate():
    ip = request.remote_addr
    if rate_limit(f"sim:{ip}", max_calls=5, window=60):
        return jsonify({"error":"Too many requests — wait a minute"}), 429
    data=request.json or {}
    n=min(int(data.get("games",500)),2000)
    ai1=BalancedAI(); ai2=BalancedAI()
    p1=PsychologyModel(); p2=PsychologyModel()
    results=[]; w1=w2=pushes=0
    for i in range(n):
        deck=make_deck()
        h1=[deal_card(deck),deal_card(deck)]
        h2=[deal_card(deck),deal_card(deck)]
        dh=[deal_card(deck),deal_card(deck)]
        while ai1.should_hit(h1,dh[0],p2,i+1):
            h1.append(deal_card(deck))
            if hand_total(h1)>21: break
        while ai2.should_hit(h2,dh[0],p1,i+1):
            h2.append(deal_card(deck))
            if hand_total(h2)>21: break
        while True:
            dval = hand_total(dh)
            soft = dval == 17 and any(c["rank"]=="A" for c in dh)
            if dval < 17 or soft: dh.append(deal_card(deck))
            else: break
        t1,t2,td=hand_total(h1),hand_total(h2),hand_total(dh)
        win1=(t1<=21)and(td>21 or t1>td); win2=(t2<=21)and(td>21 or t2>td)
        p1.record_round(win1,100,t1,t1>21,1000); p2.record_round(win2,100,t2,t2>21,1000)
        ai1.record_result(win1); ai2.record_result(win2)
        results.append({"game":i+1,"ai1_won":win1,"ai2_won":win2,"t1":t1,"t2":t2,"td":td,
                        "tilt1":p1.tilt_level,"tilt2":p2.tilt_level})
        if win1: w1+=1
        elif win2: w2+=1
        else: pushes+=1
    tda=load_td(); tda.extend(results); save_td(tda); ai1.train(tda)
    return jsonify({"games":n,"ai1_wins":w1,"ai2_wins":w2,"pushes":pushes,
                    "ai1_win_rate":round(w1/n*100,1),"ai2_win_rate":round(w2/n*100,1),
                    "ai1_final_weights":ai1.weights,"ai2_final_weights":ai2.weights,
                    "tilt_effect":round(sum(r["tilt1"] for r in results[-100:])/100,1),
                    "sample":results[-10:]})

@app.route("/api/psych_report", methods=["GET"])
def psych_report():
    sid=request.args.get("session_id","default")
    if sid not in sessions: return jsonify({"error":"No session"}),400
    return jsonify(sessions[sid]["psych"].get_profile())

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print(f"\n🎴  NEXUS BLACKJACK — http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
