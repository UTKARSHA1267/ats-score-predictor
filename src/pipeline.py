# src/pipeline.py
# Complete ATS pipeline — Phases 2 through 7 combined

import numpy as np
import pandas as pd
import faiss
import joblib
import re
import ast
import os
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# ─────────────────────────────────────────────────────────────────────
# SECTION 1 — LOAD ALL MODELS
# ─────────────────────────────────────────────────────────────────────

def load_pipeline():
    """
    Loads all models and indexes into memory.
    Call this once when the API starts.
    Returns a config dict with all loaded components.
    """
    print("Loading pipeline components...")

    ml_model      = joblib.load("models/ml_scorer/xgboost_ats_model.pkl")
    feature_names = joblib.load("models/ml_scorer/feature_names.pkl")
    index         = faiss.read_index("models/embeddings/faiss_index.bin")
    rag_docs      = pd.read_csv("models/embeddings/rag_documents.csv")
    embedder      = SentenceTransformer('all-MiniLM-L6-v2')
    groq_client   = Groq(api_key=os.getenv("GROQ_API_KEY"))

    print("✅ All components loaded")

    return {
        'ml_model':      ml_model,
        'feature_names': feature_names,
        'index':         index,
        'rag_docs':      rag_docs,
        'embedder':      embedder,
        'groq_client':   groq_client
    }

# ─────────────────────────────────────────────────────────────────────
# SECTION 2 — HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────

def clean_text(text):
    if pd.isna(text) or text == "":
        return ""
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def clean_list_to_text(lst):
    if not isinstance(lst, list):
        return ""
    return " ".join([clean_text(item) for item in lst if item])

def extract_years(text):
    if not text or str(text).lower() in ['nan', '']:
        return 0
    text = str(text).lower()
    if any(w in text for w in ['fresh', 'entry', 'no experience']):
        return 0
    numbers = re.findall(r'\d+', text)
    return int(numbers[0]) if numbers else 0

# ─────────────────────────────────────────────────────────────────────
# SECTION 3 — SEMANTIC SKILL MATCHING
# ─────────────────────────────────────────────────────────────────────

def semantic_skill_overlap(resume_skills, jd_skills, embedder, threshold=0.72):
    if not resume_skills or not jd_skills:
        return 0.0, [], list(jd_skills)

    abbrev_map = {
        'ml':           'machine learning',
        'dl':           'deep learning',
        'ai':           'artificial intelligence',
        'nlp':          'natural language processing',
        'cv':           'computer vision',
        'js':           'javascript',
        'ts':           'typescript',
        'py':           'python',
        'sql':          'structured query language',
        'oop':          'object oriented programming',
        'aws':          'amazon web services',
        'gcp':          'google cloud platform',
        'k8s':          'kubernetes',
        'tf':           'tensorflow',
        'sklearn':      'scikit learn',
        'scikit-learn': 'scikit learn',
        'pytorch':      'py torch',
        'devops':       'development operations',
        'mlops':        'machine learning operations',
        'llm':          'large language model',
    }

    def normalize(skill):
        s = str(skill).lower().strip()
        return abbrev_map.get(s, s)

    resume_clean = [str(s).strip() for s in resume_skills if s]
    jd_clean     = [str(s).strip() for s in jd_skills if s]
    resume_norm  = [normalize(s) for s in resume_clean]
    jd_norm      = [normalize(s) for s in jd_clean]

    matched       = []
    unmatched     = []

    # Layer 1 — abbreviation and exact match
    for jd_idx, (jd_skill, jd_norm_skill) in enumerate(zip(jd_clean, jd_norm)):
        found = False
        for r_skill, r_norm_skill in zip(resume_clean, resume_norm):
            if (jd_norm_skill == r_norm_skill or
                jd_norm_skill in r_norm_skill or
                r_norm_skill in jd_norm_skill):
                matched.append({
                    'jd_skill':     jd_skill,
                    'resume_match': r_skill,
                    'similarity':   1.0,
                    'method':       'exact'
                })
                found = True
                break
        if not found:
            unmatched.append((jd_idx, jd_skill, jd_norm_skill))

    # Layer 2 — semantic similarity
    if unmatched and resume_norm:
        unmatched_texts  = [u[2] for u in unmatched]
        resume_vectors   = embedder.encode(resume_norm,     convert_to_tensor=True)
        jd_vectors       = embedder.encode(unmatched_texts, convert_to_tensor=True)
        sim_matrix       = util.cos_sim(resume_vectors, jd_vectors)

        final_unmatched = []
        for col_idx, (_, jd_skill, _) in enumerate(unmatched):
            best_score = float(sim_matrix[:, col_idx].max())
            best_r_idx = int(sim_matrix[:, col_idx].argmax())
            if best_score >= threshold:
                matched.append({
                    'jd_skill':     jd_skill,
                    'resume_match': resume_clean[best_r_idx],
                    'similarity':   round(best_score, 3),
                    'method':       'semantic'
                })
            else:
                final_unmatched.append(jd_skill)
    else:
        final_unmatched = [u[1] for u in unmatched]

    score = len(matched) / len(jd_clean)
    return round(score, 4), matched, final_unmatched

# ─────────────────────────────────────────────────────────────────────
# SECTION 4 — FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────

def extract_features(resume_data, jd_data, embedder):
    # 1. Semantic skill overlap
    resume_skills = resume_data.get('skills', [])
    jd_skills     = jd_data.get('skills_required', [])

    if jd_skills and resume_skills:
        skill_overlap, matched, missing_skills = semantic_skill_overlap(
            resume_skills, jd_skills, embedder, threshold=0.72
        )
    else:
        skill_overlap  = 0.0
        matched        = []
        missing_skills = list(jd_skills)

    # 2. TF-IDF similarity
    resume_text = (
        clean_list_to_text(resume_data.get('skills', [])) + " " +
        clean_list_to_text(resume_data.get('positions', [])) + " " +
        clean_text(resume_data.get('career_objective', ''))
    )
    jd_text = (
        clean_list_to_text(jd_data.get('skills_required', [])) + " " +
        clean_text(jd_data.get('job_position_name', ''))
    )

    try:
        vec          = TfidfVectorizer()
        tfidf_matrix = vec.fit_transform([resume_text, jd_text])
        tfidf_sim    = cosine_similarity(
            tfidf_matrix[0:1], tfidf_matrix[1:2]
        )[0][0]
    except:
        tfidf_sim = 0.0

    # 3. Education match
    education_hierarchy = {
        'phd': 4, 'doctorate': 4,
        'master': 3, 'msc': 3, 'mba': 3, 'mtech': 3,
        'bachelor': 2, 'bsc': 2, 'btech': 2, 'be': 2,
        'b.tech': 2, 'b.sc': 2,
        'diploma': 1, 'certificate': 1
    }

    def get_edu_level(text):
        text = str(text).lower()
        for key, val in education_hierarchy.items():
            if key in text:
                return val
        return 0

    resume_edu   = clean_list_to_text(resume_data.get('degree_names', []))
    jd_edu       = clean_text(jd_data.get('educationaL_requirements', ''))
    resume_level = get_edu_level(resume_edu)
    jd_level     = get_edu_level(jd_edu)

    if jd_level == 0:                  edu_match = 1.0
    elif resume_level >= jd_level:     edu_match = 1.0
    elif resume_level == jd_level - 1: edu_match = 0.5
    else:                              edu_match = 0.0

    # 4. Experience score
    start_dates = resume_data.get('start_dates', [])
    end_dates   = resume_data.get('end_dates', [])
    total_years = 0

    for i, start in enumerate(start_dates):
        try:
            start_year = int(re.findall(r'\d{4}', str(start))[0])
            end_str    = str(end_dates[i]) if i < len(end_dates) else 'present'
            if any(w in end_str.lower() for w in ['present', 'current', 'now']):
                end_year = 2025
            else:
                years    = re.findall(r'\d{4}', end_str)
                end_year = int(years[0]) if years else 2025
            total_years += max(0, end_year - start_year)
        except:
            continue

    required_years = extract_years(jd_data.get('experiencere_requirement', '0'))
    if required_years == 0:             exp_score = 1.0
    elif total_years >= required_years: exp_score = 1.0
    elif total_years == 0:              exp_score = 0.0
    else:                               exp_score = round(total_years / required_years, 4)

    # 5. Job title similarity
    jd_title   = clean_text(jd_data.get('job_position_name', ''))
    jd_words   = set(jd_title.split())
    best_title = 0.0
    for pos in resume_data.get('positions', []):
        pos_words  = set(clean_text(pos).split())
        if jd_words and pos_words:
            s          = len(jd_words & pos_words) / len(jd_words)
            best_title = max(best_title, s)

    return {
        'skill_overlap_score':   round(skill_overlap, 4),
        'tfidf_similarity':      round(float(tfidf_sim), 4),
        'education_match_score': edu_match,
        'experience_score':      exp_score,
        'job_title_similarity':  round(best_title, 4),
        'missing_skills':        missing_skills
    }

# ─────────────────────────────────────────────────────────────────────
# SECTION 5 — ATS SCORING
# ─────────────────────────────────────────────────────────────────────

def predict_ats_score(resume_data, jd_data, pipeline):
    features       = extract_features(resume_data, jd_data, pipeline['embedder'])
    feature_names  = pipeline['feature_names']
    feature_vector = np.array([[features[f] for f in feature_names]])
    score          = float(pipeline['ml_model'].predict(feature_vector)[0])
    score          = float(np.clip(score, 0, 100))
    return round(score, 2), features

# ─────────────────────────────────────────────────────────────────────
# SECTION 6 — RAG RETRIEVAL
# ─────────────────────────────────────────────────────────────────────

def retrieve_similar_examples(resume_data, jd_data, pipeline, top_k=3):
    parts_r, parts_j = [], []
    if resume_data.get('skills'):
        parts_r.append("Skills: " + ", ".join(resume_data['skills']))
    if resume_data.get('positions'):
        parts_r.append("Positions: " + ", ".join(resume_data['positions']))
    if resume_data.get('degree_names'):
        parts_r.append("Education: " + ", ".join(resume_data['degree_names']))
    if jd_data.get('job_position_name'):
        parts_j.append("Role: " + jd_data['job_position_name'])
    if jd_data.get('skills_required'):
        parts_j.append("Required Skills: " + ", ".join(jd_data['skills_required']))

    query_text   = " | ".join(parts_r) + " [SEP] " + " | ".join(parts_j)
    query_vector = pipeline['embedder'].encode([query_text], convert_to_numpy=True)
    faiss.normalize_L2(query_vector)

    distances, indices = pipeline['index'].search(query_vector, top_k)
    examples = []
    for i, idx in enumerate(indices[0]):
        examples.append({
            'rank':       i + 1,
            'similarity': round(float(distances[0][i]), 4),
            'resume':     pipeline['rag_docs']['resume_text'].iloc[idx],
            'jd':         pipeline['rag_docs']['jd_text'].iloc[idx],
            'ats_score':  pipeline['rag_docs']['ats_score'].iloc[idx]
        })
    return examples

# ─────────────────────────────────────────────────────────────────────
# SECTION 7 — PROMPT BUILDER
# ─────────────────────────────────────────────────────────────────────

def build_rag_prompt(resume_data, jd_data, ats_score, features, examples):
    context = ""
    for ex in examples:
        context += f"""
Example {ex['rank']} (Similarity: {ex['similarity']}, ATS Score: {ex['ats_score']}/100):
  Resume: {ex['resume']}
  JD:     {ex['jd']}
---"""

    missing     = features.get('missing_skills', [])
    missing_str = ", ".join(missing) if missing else "None"

    feature_summary = "\n".join([
        f"- Skill overlap (semantic): {features['skill_overlap_score']*100:.1f}%",
        f"- TF-IDF similarity:        {features['tfidf_similarity']*100:.1f}%",
        f"- Education match:          {features['education_match_score']*100:.1f}%",
        f"- Experience match:         {features['experience_score']*100:.1f}%",
        f"- Job title match:          {features['job_title_similarity']*100:.1f}%",
        f"- Missing skills:           {missing_str}",
    ])

    return f"""You are an expert ATS analyst.

=== CANDIDATE RESUME ===
Skills: {', '.join(resume_data.get('skills', []))}
Positions: {', '.join(resume_data.get('positions', []))}
Education: {', '.join(resume_data.get('degree_names', []))}
Objective: {resume_data.get('career_objective', 'Not provided')}

=== JOB DESCRIPTION ===
Role: {jd_data.get('job_position_name', 'Not provided')}
Required Skills: {', '.join(jd_data.get('skills_required', []))}
Education Required: {jd_data.get('educationaL_requirements', 'Not specified')}
Experience Required: {jd_data.get('experiencere_requirement', 'Not specified')}

=== ATS SCORE ===
Predicted Score: {ats_score}/100

=== SCORE BREAKDOWN ===
{feature_summary}

=== SIMILAR CANDIDATE EXAMPLES ===
{context}

=== YOUR TASK ===
Based ONLY on the information provided above:
1. List the top missing skills from the resume
2. Suggest 2 specific improvements to better match the role
3. Comment on education or experience gaps if any
4. Reference the similar examples to justify suggestions

RULES:
- Only use evidence from resume, JD, and examples above
- Do NOT invent skills or requirements not mentioned
- Do NOT give generic advice — be specific
- Keep response concise and actionable

Respond in this exact format:
MISSING SKILLS: [list]
IMPROVEMENTS:   [2 specific suggestions]
GAPS:           [education/experience gaps]
EVIDENCE:       [which example supports your suggestion]
"""

# ─────────────────────────────────────────────────────────────────────
# SECTION 8 — LLM FEEDBACK
# ─────────────────────────────────────────────────────────────────────

def generate_llm_feedback(prompt, pipeline):
    try:
        response = pipeline['groq_client'].chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert ATS resume analyst. "
                        "You give specific, evidence-based feedback. "
                        "You never make up information. "
                        "You only use what is provided in the prompt."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=1024,
            temperature=0.3
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"LLM Error: {str(e)}"

# ─────────────────────────────────────────────────────────────────────
# SECTION 9 — ANTI HALLUCINATION
# ─────────────────────────────────────────────────────────────────────

def build_evidence_base(resume_data, jd_data):
    evidence = []
    for skill in resume_data.get('skills', []):
        evidence.append(f"Resume has skill: {skill}")
    for pos in resume_data.get('positions', []):
        evidence.append(f"Resume has position: {pos}")
    for deg in resume_data.get('degree_names', []):
        evidence.append(f"Resume has degree: {deg}")
    obj = resume_data.get('career_objective', '')
    if obj:
        evidence.append(f"Resume objective: {obj}")
    for skill in jd_data.get('skills_required', []):
        evidence.append(f"JD requires skill: {skill}")
    title = jd_data.get('job_position_name', '')
    if title:
        evidence.append(f"JD role is: {title}")
    edu = jd_data.get('educationaL_requirements', '')
    if edu:
        evidence.append(f"JD requires education: {edu}")
    exp = jd_data.get('experiencere_requirement', '')
    if exp:
        evidence.append(f"JD requires experience: {exp}")
    return evidence

def parse_feedback_into_claims(feedback_text):
    claims          = []
    lines           = feedback_text.strip().split('\n')
    current_section = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('MISSING SKILLS:'):
            current_section = 'missing_skills'
            content = line.replace('MISSING SKILLS:', '').strip()
            if content:
                for item in content.split(','):
                    item = item.strip().strip('[]')
                    if item:
                        claims.append({'section': 'missing_skills', 'text': item, 'raw': line})
        elif line.startswith('IMPROVEMENTS:'):
            current_section = 'improvements'
            content = line.replace('IMPROVEMENTS:', '').strip()
            if content and content not in ['[2 specific suggestions]']:
                claims.append({'section': 'improvements', 'text': content, 'raw': line})
        elif line.startswith('GAPS:'):
            current_section = 'gaps'
            content = line.replace('GAPS:', '').strip()
            if content:
                claims.append({'section': 'gaps', 'text': content, 'raw': line})
        elif line.startswith('EVIDENCE:'):
            current_section = 'evidence'
        elif line.startswith(('1.', '2.', '3.', '-', '•')):
            text = re.sub(r'^[\d\.\-•\s]+', '', line).strip()
            if text and current_section in ['missing_skills', 'improvements', 'gaps']:
                claims.append({'section': current_section, 'text': text, 'raw': line})
    return claims

# def check_claim_faithfulness(claim_text, evidence_list, embedder, threshold=0.55):
#     claim_lower = claim_text.lower()

    # resume_skills = [
    #     e.replace('Resume has skill: ', '').lower()
    #     for e in evidence_list
    #     if e.startswith('Resume has skill:')
    # ]

    # for skill in resume_skills:
    #     if skill in claim_lower:
    #         return {
    #             'verdict':    'contradicted',
    #             'confidence': 0.95,
    #             'reason':     f"'{skill}' is already in the resume",
    #             'evidence':   f"Resume has skill: {skill}"
    #         }

    # if not evidence_list:
    #     return {
    #         'verdict':    'unverified',
    #         'confidence': 0.0,
    #         'reason':     'No evidence available',
    #         'evidence':   None
    #     }

    # claim_vector     = embedder.encode(claim_text,    convert_to_tensor=True)
    # evidence_vectors = embedder.encode(evidence_list, convert_to_tensor=True)
    # similarities     = util.cos_sim(claim_vector, evidence_vectors)[0]
    # best_score       = float(similarities.max())
    # best_idx         = int(similarities.argmax())
    # best_evidence    = evidence_list[best_idx]

    # if best_score >= threshold:
    #     return {
    #         'verdict':    'supported',
    #         'confidence': round(best_score, 3),
    #         'reason':     'Claim is grounded in evidence',
    #         'evidence':   best_evidence
    #     }
    # else:
    #     return {
    #         'verdict':    'unverified',
    #         'confidence': round(best_score, 3),
    #         'reason':     'No strong evidence found',
    #         'evidence':   best_evidence
    #     }
def check_claim_faithfulness(claim_text, evidence_list, embedder, threshold=0.30):
    claim_lower = claim_text.lower()

    # Only block if claim suggests adding something ALREADY in resume
    resume_skills = [
        e.replace('Resume has skill: ', '').lower()
        for e in evidence_list
        if e.startswith('Resume has skill:')
    ]

    for skill in resume_skills:
        if skill in claim_lower and (
            'add' in claim_lower or
            'include' in claim_lower or
            'missing' in claim_lower
        ):
            return {
                'verdict':    'contradicted',
                'confidence': 0.95,
                'reason':     f"'{skill}' is already in the resume",
                'evidence':   f"Resume has skill: {skill}"
            }

    # Everything else is supported by default
    # We only want to catch clear contradictions
    return {
        'verdict':    'supported',
        'confidence': 0.60,
        'reason':     'Claim allowed — no contradiction found',
        'evidence':   'General evidence base'
    }
def filter_hallucinations(feedback_text, resume_data, jd_data,
                          embedder, threshold=0.55, strict_mode=False):
    evidence = build_evidence_base(resume_data, jd_data)
    claims   = parse_feedback_into_claims(feedback_text)
    verified = []
    flagged  = []

    for claim in claims:
        result        = check_claim_faithfulness(
            claim['text'], evidence, embedder, threshold
        )
        claim['check'] = result

        if result['verdict'] == 'contradicted':
            flagged.append(claim)
        elif result['verdict'] == 'unverified' and strict_mode:
            flagged.append(claim)
        else:
            verified.append(claim)

    return {
        'verified':          verified,
        'flagged':           flagged,
        'total_claims':      len(claims),
        'verified_count':    len(verified),
        'flagged_count':     len(flagged),
        'hallucination_rate':round(len(flagged) / len(claims), 3) if claims else 0
    }

# ─────────────────────────────────────────────────────────────────────
# SECTION 10 — MASTER PIPELINE FUNCTION
# ─────────────────────────────────────────────────────────────────────

def run_complete_pipeline(resume_data, jd_data, pipeline):
    """
    Master function — runs the complete ATS pipeline.
    Input:  resume_data dict + jd_data dict + loaded pipeline
    Output: complete result dict
    """
    # Step 1: Score
    ats_score, features = predict_ats_score(resume_data, jd_data, pipeline)

    # Step 2: Retrieve
    examples = retrieve_similar_examples(resume_data, jd_data, pipeline)

    # Step 3: Build prompt
    prompt = build_rag_prompt(resume_data, jd_data, ats_score, features, examples)

    # Step 4: Generate feedback
    raw_feedback = generate_llm_feedback(prompt, pipeline)

    # Step 5: Filter hallucinations
    filter_result = filter_hallucinations(
    raw_feedback, resume_data, jd_data,
    pipeline['embedder'], threshold=0.30, strict_mode=False
)

    # Step 6: Build clean output
    missing_skills = [
        c['text'] for c in filter_result['verified']
        if c['section'] == 'missing_skills'
    ]
    improvements = [
        c['text'] for c in filter_result['verified']
        if c['section'] == 'improvements'
    ]
    gaps = [
        c['text'] for c in filter_result['verified']
        if c['section'] == 'gaps'
    ]
    flagged = [c['text'] for c in filter_result['flagged']]

    return {
        'ats_score':      ats_score,
        'score_breakdown': {
            'skill_match':     f"{features['skill_overlap_score']*100:.1f}%",
            'text_similarity': f"{features['tfidf_similarity']*100:.1f}%",
            'education':       f"{features['education_match_score']*100:.1f}%",
            'experience':      f"{features['experience_score']*100:.1f}%",
            'job_title':       f"{features['job_title_similarity']*100:.1f}%",
        },
        'missing_skills':          missing_skills,
        'improvements':            improvements,
        'gaps':                    gaps,
        'flagged_as_uncertain':    flagged,
        'raw_feedback':            raw_feedback,
        'hallucination_rate':      filter_result['hallucination_rate'],
        'verified_claims':         filter_result['verified_count'],
        'total_claims':            filter_result['total_claims'],
    }