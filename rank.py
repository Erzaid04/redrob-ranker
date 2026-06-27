"""
Redrob AI Hackathon — Intelligent Candidate Ranking System
Author: Zaid (Team)
Run: python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import json
import csv
import argparse
import math
from datetime import datetime, date
import re

# ============================================================
# CONSTANTS — derived directly from the Job Description
# ============================================================

# Title → base score mapping (0–35 pts). JD wants 5-9yr AI/ML at product companies.
TITLE_SCORES = {
    # Strong fit — these are the people JD is written for
    "ml engineer": 35, "machine learning engineer": 35,
    "senior ml engineer": 35, "senior machine learning engineer": 35,
    "ai engineer": 35, "senior ai engineer": 35,
    "nlp engineer": 35, "applied scientist": 32,
    "research scientist": 30,
    "search engineer": 30, "ranking engineer": 30,
    "junior ml engineer": 22, "junior machine learning engineer": 22,

    # Moderate fit — good signal, but not exact
    "data scientist": 24, "senior data scientist": 26,
    "lead data scientist": 24, "principal data scientist": 22,

    # Adjacent technical — some probability of fit
    "backend engineer": 13, "senior backend engineer": 15,
    "software engineer": 11, "senior software engineer": 13,
    "data engineer": 12, "senior data engineer": 14,
    "full stack developer": 9, "cloud engineer": 9,
    "devops engineer": 7,

    # JD explicitly excludes these titles
    "marketing manager": -8, "hr manager": -8,
    "operations manager": -8, "accountant": -10,
    "graphic designer": -10, "content writer": -8,
    "civil engineer": -10, "mechanical engineer": -10,
    "sales executive": -8, "customer support": -8,
    "project manager": -5, "business analyst": -3,
}

# Skills that directly map to JD requirements — (base_points, max_cap)
CORE_SKILLS = {
    # Required: embeddings-based retrieval — 5 pts each
    "sentence-transformers": 5, "sentence transformers": 5,
    "bge": 5, "e5": 5, "openai embeddings": 5,
    "cohere embeddings": 4, "ada": 3,

    # Required: vector DBs / hybrid search
    "pinecone": 5, "weaviate": 5, "qdrant": 5,
    "milvus": 5, "faiss": 5, "elasticsearch": 4,
    "opensearch": 4, "chroma": 3, "pgvector": 3,

    # Required: strong Python
    "python": 3,

    # Required: evaluation frameworks
    "ndcg": 5, "mrr": 5, "map": 5, "a/b testing": 4,
    "ranking evaluation": 4, "offline evaluation": 3,

    # Strong NLP/ML signals
    "nlp": 4, "transformers": 4, "bert": 4,
    "hugging face": 4, "huggingface": 4,
    "retrieval augmented generation": 4, "rag": 4,
    "semantic search": 4, "dense retrieval": 4,

    # Nice-to-haves: LLM fine-tuning
    "lora": 3, "qlora": 3, "peft": 3,
    "fine-tuning": 2, "fine-tuning llms": 3,
    "instruction tuning": 2,

    # Nice-to-haves: learning-to-rank
    "learning to rank": 3, "ltr": 3,
    "xgboost": 2, "lambdamart": 3,

    # Good ML skills
    "deep learning": 3, "pytorch": 3, "tensorflow": 2,
    "scikit-learn": 2, "sklearn": 2,
    "recommendation systems": 3, "ranking": 3,

    # Platform signals
    "spark": 2, "kafka": 2, "airflow": 2,
    "aws": 2, "gcp": 2, "azure": 2,
}

# JD says do NOT want CV/speech-primary without NLP
CV_SPEECH_SKILLS = {
    "computer vision", "image classification", "object detection",
    "speech recognition", "tts", "audio processing",
    "image segmentation", "face recognition", "pose estimation",
}

# Companies JD explicitly calls out as poor fit
CONSULTING_COMPANIES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree",
    "mphasis", "hexaware", "l&t infotech"
}

# Reference date for activity calculations
TODAY = date(2026, 6, 18)


# ============================================================
# HONEYPOT DETECTION
# ============================================================

def is_honeypot(candidate: dict) -> bool:
    """
    Detect candidates with subtly impossible profiles.
    JD warns: ~80 honeypots in dataset. Top 10% honeypot rate = disqualified.
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    yoe = profile.get("years_of_experience", 0)

    # Check 1: years_of_experience vs actual career history
    total_career_months = sum(j.get("duration_months", 0) for j in career)
    if yoe > 0 and total_career_months > 0:
        career_years = total_career_months / 12
        if yoe > career_years * 2.5 and yoe > 10:
            return True  # Claimed much more exp than history shows

    # Check 2: Expert skills with 0 months duration — impossible
    expert_zero_duration = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0
    )
    if expert_zero_duration >= 5:
        return True

    # Check 3: Too many "expert" skills overall (unrealistic)
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    if expert_count >= 12:
        return True

    # Check 4: Profile completeness suspiciously perfect yet no real activity
    pc = signals.get("profile_completeness_score", 0)
    last_active = signals.get("last_active_date", "2020-01-01")
    try:
        days_inactive = (TODAY - date.fromisoformat(last_active)).days
    except Exception:
        days_inactive = 999
    if pc > 95 and days_inactive > 400:
        return True

    return False


# ============================================================
# SCORING COMPONENTS
# ============================================================

def score_title(candidate: dict) -> float:
    """Title fit: does their role match what JD actually needs?"""
    title = candidate["profile"].get("current_title", "").lower().strip()

    # Exact match first
    if title in TITLE_SCORES:
        return TITLE_SCORES[title]

    # Partial match — check if title contains key phrases
    score = 0
    if any(kw in title for kw in ["machine learning", "ml ", " ml", "deep learning"]):
        score = max(score, 28)
    if any(kw in title for kw in ["ai ", " ai", "artificial intelligence"]):
        score = max(score, 28)
    if "nlp" in title or "natural language" in title:
        score = max(score, 28)
    if "data scientist" in title:
        score = max(score, 22)
    if "search" in title and ("engineer" in title or "scientist" in title):
        score = max(score, 25)
    if any(kw in title for kw in ["software engineer", "backend engineer", "engineer"]):
        score = max(score, 10)

    # Explicit negatives
    if any(kw in title for kw in ["marketing", "accountant", "hr ", " hr", "mechanical",
                                   "civil", "sales", "graphic", "content writer"]):
        score = min(score, -8)

    return score


def score_skills(candidate: dict) -> float:
    """Skills match against JD requirements (max ~25 pts)."""
    skills_list = candidate.get("skills", [])
    total = 0.0
    has_cv_speech = False
    has_nlp_core = False

    seen_skills = set()
    for skill_obj in skills_list:
        name = skill_obj.get("name", "").lower().strip()
        proficiency = skill_obj.get("proficiency", "beginner")
        duration = skill_obj.get("duration_months", 0)
        endorsements = skill_obj.get("endorsements", 0)

        # Proficiency multiplier
        prof_mult = {"beginner": 0.6, "intermediate": 0.85,
                     "advanced": 1.0, "expert": 1.1}.get(proficiency, 0.7)

        # Duration trust factor (low duration with high proficiency = suspicious)
        dur_mult = 1.0
        if duration < 3 and proficiency in ("advanced", "expert"):
            dur_mult = 0.5
        elif duration >= 24:
            dur_mult = 1.1

        # Endorsements signal
        end_mult = 1.0
        if endorsements >= 20:
            end_mult = 1.1
        elif endorsements == 0 and proficiency in ("advanced", "expert"):
            end_mult = 0.8

        # Check core skills
        for core_name, pts in CORE_SKILLS.items():
            if core_name in name and core_name not in seen_skills:
                seen_skills.add(core_name)
                total += pts * prof_mult * dur_mult * end_mult
                if core_name in ("nlp", "transformers", "bert", "semantic search", "rag"):
                    has_nlp_core = True

        # Track CV/speech specialization
        if name in CV_SPEECH_SKILLS:
            has_cv_speech = True

    # Penalty: CV/speech focus without NLP core (JD explicitly excludes this)
    if has_cv_speech and not has_nlp_core:
        total = max(0, total - 8)

    return min(total, 25.0)


def score_experience(candidate: dict) -> float:
    """Experience quality: years, company type, career trajectory (max 20 pts)."""
    profile = candidate["profile"]
    career = candidate.get("career_history", [])
    score = 0.0

    # Years of experience — JD wants 5-9 (ideal sweet spot)
    yoe = profile.get("years_of_experience", 0)
    if 5 <= yoe <= 9:
        yoe_score = 10
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        yoe_score = 8
    elif 3 <= yoe < 4 or 12 < yoe <= 14:
        yoe_score = 5
    elif 2 <= yoe < 3:
        yoe_score = 3
    elif yoe < 2:
        yoe_score = 1
    else:  # >14 years — likely over-experienced
        yoe_score = 4
    score += yoe_score

    if not career:
        return score

    # Company quality: product companies > consulting (JD is explicit)
    total_months = sum(j.get("duration_months", 0) for j in career)
    consulting_months = 0
    ai_company_months = 0

    for job in career:
        company = job.get("company", "").lower()
        description = job.get("description", "").lower()
        dur = job.get("duration_months", 0)

        if any(c in company for c in CONSULTING_COMPANIES):
            consulting_months += dur

        # AI/tech product company signals in description
        if any(kw in description for kw in
               ["ranking", "retrieval", "embedding", "recommendation",
                "search", "nlp", "llm", "ml model", "production ml"]):
            ai_company_months += dur

    # Consulting penalty
    if total_months > 0:
        consulting_ratio = consulting_months / total_months
        if consulting_ratio >= 1.0:
            score -= 8  # Entirely consulting = strong penalty per JD
        elif consulting_ratio >= 0.7:
            score -= 4
        elif consulting_ratio >= 0.5:
            score -= 2

    # AI/product experience bonus
    if total_months > 0:
        ai_ratio = ai_company_months / total_months
        score += min(ai_ratio * 10, 8)

    # Tenure stability bonus (JD wants 3+ year commitment)
    long_tenures = sum(1 for j in career if j.get("duration_months", 0) >= 24)
    if long_tenures >= 2:
        score += 2

    return max(0, min(score, 20.0))


def score_behavioral(candidate: dict) -> float:
    """Platform behavioral signals — is this person actually reachable? (max 15 pts)"""
    signals = candidate.get("redrob_signals", {})
    score = 0.0

    # Open to work flag
    if signals.get("open_to_work_flag", False):
        score += 3.0

    # Recency of activity — JD notes 6+ month inactive is problematic
    last_active = signals.get("last_active_date", "2020-01-01")
    try:
        days_inactive = (TODAY - date.fromisoformat(last_active)).days
    except Exception:
        days_inactive = 999

    if days_inactive <= 7:
        score += 4.0
    elif days_inactive <= 30:
        score += 3.5
    elif days_inactive <= 60:
        score += 3.0
    elif days_inactive <= 90:
        score += 2.0
    elif days_inactive <= 180:
        score += 1.0
    else:
        score += 0  # Likely not available

    # Response rate — hiring depends on being reachable
    rr = signals.get("recruiter_response_rate", 0)
    if rr >= 0.7:
        score += 3.0
    elif rr >= 0.5:
        score += 2.0
    elif rr >= 0.3:
        score += 1.0
    else:
        score += 0

    # Notice period — shorter is better (JD prefers sub-30-day)
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        score += 3.0
    elif notice <= 60:
        score += 1.5
    elif notice <= 90:
        score += 0.5
    else:
        score += 0  # >90 days = barrier

    # GitHub activity (signal of active coding)
    github = signals.get("github_activity_score", -1)
    if github > 60:
        score += 2.0
    elif github > 30:
        score += 1.0
    elif github >= 0:
        score += 0.3

    return min(score, 15.0)


def score_education(candidate: dict) -> float:
    """Education: CS/ML field + institution tier (max 5 pts)."""
    education = candidate.get("education", [])
    if not education:
        return 1.0  # Not a dealbreaker for senior AI roles

    best_score = 0.0
    for edu in education:
        s = 0.0
        field = edu.get("field_of_study", "").lower()
        tier = edu.get("tier", "tier_4")
        degree = edu.get("degree", "").lower()

        # Relevant field
        if any(kw in field for kw in
               ["computer science", "machine learning", "artificial intelligence",
                "data science", "information technology", "computer engineering",
                "statistics", "mathematics", "electrical engineering"]):
            s += 3.0
        elif any(kw in field for kw in ["engineering", "information", "physics"]):
            s += 1.5

        # Institution tier
        tier_scores = {"tier_1": 2.0, "tier_2": 1.5, "tier_3": 1.0,
                       "tier_4": 0.5, "unknown": 0.5}
        s += tier_scores.get(tier, 0.5)

        best_score = max(best_score, s)

    return min(best_score, 5.0)


def score_location(candidate: dict) -> float:
    """Location preference from JD: Pune, Noida, Hyderabad, Mumbai, Bangalore, India (max 3 pts)."""
    profile = candidate["profile"]
    country = profile.get("country", "").lower()
    location = profile.get("location", "").lower()
    signals = candidate.get("redrob_signals", {})

    if country == "india":
        preferred_cities = ["pune", "noida", "noida", "hyderabad",
                           "bangalore", "bengaluru", "mumbai", "delhi"]
        if any(city in location for city in preferred_cities):
            return 3.0
        return 2.0  # India but different city
    elif signals.get("willing_to_relocate", False):
        return 1.0  # Willing to move
    return 0.0


# ============================================================
# MAIN SCORING FUNCTION
# ============================================================

def score_candidate(candidate: dict) -> tuple:
    """
    Returns (total_score, component_dict, reasoning_string)
    Total score normalized 0–1 for submission.
    """
    # Honeypot check first
    if is_honeypot(candidate):
        return (0.01, {}, "honeypot: profile contains impossible characteristics")

    components = {
        "title":      score_title(candidate),
        "skills":     score_skills(candidate),
        "experience": score_experience(candidate),
        "behavioral": score_behavioral(candidate),
        "education":  score_education(candidate),
        "location":   score_location(candidate),
    }

    # Weighted total (raw max ≈ 103)
    raw = (
        components["title"]      +   # 35 pts
        components["skills"]     +   # 25 pts
        components["experience"] +   # 20 pts
        components["behavioral"] +   # 15 pts
        components["education"]  +   # 5 pts
        components["location"]       # 3 pts
    )

    # Normalize to 0-1 (assuming max meaningful raw = 103)
    score = max(0.0, min(1.0, raw / 103.0))

    # Build reasoning
    reasoning = build_reasoning(candidate, components, score)

    return (score, components, reasoning)


def build_reasoning(candidate: dict, components: dict, score: float) -> str:
    """Generate honest, profile-specific reasoning for submission."""
    profile = candidate["profile"]
    signals = candidate.get("redrob_signals", {})

    title = profile.get("current_title", "Unknown")
    yoe = profile.get("years_of_experience", 0)
    location = profile.get("location", "")
    country = profile.get("country", "")
    rr = signals.get("recruiter_response_rate", 0)
    notice = signals.get("notice_period_days", 90)

    strengths = []
    concerns = []

    if components["title"] >= 25:
        strengths.append(f"{title} with {yoe:.1f} yrs")
    elif components["title"] >= 10:
        strengths.append(f"technical background ({title})")

    if components["skills"] >= 15:
        strengths.append("strong AI/ML skill match (embeddings/vector DBs/NLP)")
    elif components["skills"] >= 8:
        strengths.append("partial AI skill alignment")

    if components["behavioral"] >= 10:
        strengths.append(f"high engagement (response rate {rr:.0%})")
    elif notice <= 30:
        strengths.append(f"notice period {notice}d")

    if components["location"] >= 2:
        strengths.append(f"{location} {country} location match")

    if components["experience"] < 5:
        concerns.append("limited product-company AI experience")
    if components["behavioral"] < 5:
        concerns.append("low platform activity")
    if notice > 90:
        concerns.append(f"long notice ({notice}d)")

    reason = "; ".join(strengths[:3])
    if concerns:
        reason += ". Concern: " + ", ".join(concerns[:2])

    return reason[:200]  # Keep within reasonable length


# ============================================================
# MAIN PIPELINE
# ============================================================

def rank_candidates(candidates_path: str, output_path: str):
    print(f"Loading candidates from {candidates_path}...")
    candidates = []
    with open(candidates_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)
        if first_char == "[":
            # JSON array format (sample_candidates.json)
            candidates = json.load(f)
        else:
            # JSONL format (candidates.jsonl)
            for line in f:
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))

    print(f"Loaded {len(candidates):,} candidates. Scoring...")

    # Score all candidates
    results = []
    for i, cand in enumerate(candidates):
        if i % 10000 == 0:
            print(f"  {i:,}/{len(candidates):,} processed...")

        cid = cand.get("candidate_id", f"UNKNOWN_{i}")
        score, components, reasoning = score_candidate(cand)
        results.append((cid, score, reasoning))

    # Sort by score descending, then candidate_id ascending (tie-break rule)
    results.sort(key=lambda x: (-x[1], x[0]))

    # Take top 100
    top100 = results[:100]

    # Write output CSV
    print(f"\nWriting top 100 to {output_path}...")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (cid, score, reasoning) in enumerate(top100, start=1):
            writer.writerow([cid, rank, f"{score:.4f}", reasoning])

    print(f"\nDone! Top 3:")
    for rank, (cid, score, reasoning) in enumerate(top100[:3], start=1):
        print(f"  Rank {rank}: {cid} | score={score:.4f}")
        print(f"    {reasoning}")

    return top100


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="candidates.jsonl")
    parser.add_argument("--out", default="submission.csv")
    args = parser.parse_args()

    rank_candidates(args.candidates, args.out)
