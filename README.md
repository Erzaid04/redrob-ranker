# Redrob AI Hackathon — Intelligent Candidate Ranking

**Team:** Zaid  
**Challenge:** Data & AI Challenge — India Runs Hack2Skill by Redrob  
**Approach:** Multi-signal rule-based scoring with behavioral modifiers

## Quick Start

```bash
# Install requirements (standard library only!)
pip install -r requirements.txt   # nothing to install

# Rank candidates
python rank.py --candidates ./candidates.jsonl --out ./submission.csv

# Validate output
python validate_submission.py submission.csv
```

**Runtime:** ~8 seconds on CPU (16GB RAM). No GPU. No network.

## Architecture

### Core Problem
The JD explicitly warns against keyword matching. A Marketing Manager with all the right AI keywords is NOT a fit. A Backend Engineer who built production ranking systems at a product company IS a fit.

### Scoring System (100 pts total)

| Component | Weight | What it measures |
|-----------|--------|-----------------|
| Title Fit | 35 pts | Role alignment to JD (ML Eng=35, Marketing=-8) |
| Skills Match | 25 pts | Embeddings, vector DBs, evaluation frameworks, NLP |
| Experience Quality | 20 pts | Years (5-9 ideal), product vs consulting ratio |
| Behavioral Signals | 15 pts | Response rate, recency, notice period, GitHub |
| Education | 5 pts | CS/ML field + institution tier |
| Location | 3 pts | India cities per JD preference |

### Key Design Decisions

**Why NOT just semantic search?**  
The compute constraint (5 min, CPU, no network) and the JD's explicit anti-patterns make rule-based scoring more reliable. Semantic embeddings would require precomputation of 100K vectors, which may exceed memory or time. Our approach runs in 8 seconds.

**Honeypot Detection**  
We detect and heavily penalize profiles with impossible characteristics:
- Years of experience claimed >> career history total
- Expert proficiency in 10+ skills with 0 months duration
- Profile completeness >95% but inactive for 400+ days

**Consulting Company Penalty**  
Per the JD: "People who have only worked at consulting firms (TCS, Infosys, Wipro, Accenture) in their entire career" are explicitly excluded.

**Behavioral Signals as Multiplier**  
A perfect-on-paper candidate who hasn't logged in for 6 months is not actually hireable. We treat behavioral signals as critical modifiers, not just bonuses.

### What the Ground Truth Likely Rewards
- NDCG@10 = 50% of score → **top 10 must be exceptional**
- Candidates in the 5-9yr experience band with actual AI/ML titles
- Active on platform + fast response + short notice period
- India-based (Pune/Noida/Bangalore/Hyderabad preferred)

## Files

```
rank.py                    # Main ranking script
requirements.txt           # Dependencies (stdlib only)
submission_metadata.yaml   # Team metadata for submission
submission.csv             # Final ranked output (100 rows)
validate_submission.py     # Validator from hackathon bundle
README.md                  # This file
```

## Reproduce

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

Completes in under 10 seconds on any modern CPU. No preprocessing required.
