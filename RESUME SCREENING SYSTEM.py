"""
RESUME SCREENING SYSTEM
Automated candidate ranking based on job description matching
"""



import pandas as pd  # For handling data in tables (like Excel but in Python)
import numpy as np  # For numerical operations (added to fix the error)
import re  # Regular expressions - for cleaning text (removing symbols, extra spaces)
import nltk  # Natural Language Toolkit - for text processing
from nltk.corpus import stopwords  # Common words like 'the', 'and' that we remove
from nltk.tokenize import word_tokenize  # Splits text into individual words
from nltk.stem import WordNetLemmatizer  # Converts words to base form (running -> run)

# Download required NLTK data (only needed first time)
nltk.download('punkt', quiet=True)  # For sentence/word tokenization
nltk.download('stopwords', quiet=True)  # For stop words list
nltk.download('wordnet', quiet=True)  # For lemmatization (word base forms)
nltk.download('averaged_perceptron_tagger', quiet=True)  # For part-of-speech tagging

# Machine learning and similarity calculations
from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text to numerical vectors
from sklearn.metrics.pairwise import cosine_similarity  # Measures similarity between vectors



# Read the CSV file containing resumes
# The file has columns: ID, Resume_str, Resume_html, Category
df = pd.read_csv(r'C:\Users\Sobot\PycharmProjects\FUTURE_ML_03\Resume.csv', encoding ='latin1')  # df = DataFrame (like a table in memory)

# Display basic information about the dataset

print("RESUME SCREENING SYSTEM")

print(f"\n Dataset loaded: {len(df)} resumes found")
print(f" Columns available: {list(df.columns)}")
print(f" Unique categories: {df['Category'].nunique()} different job categories")




def clean_text(text):
    """
    Cleans raw resume text by:
    - Removing special characters and numbers
    - Converting to lowercase
    - Removing stop words (common words like 'the', 'and')
    - Lemmatizing words (running -> run)

    Args:
        text: Raw text string from resume

    Returns:
        Cleaned text string
    """

    # Check if text is missing (NaN) or not a string
    if pd.isna(text) or not isinstance(text, str):
        return ""  # Return empty string for invalid entries

    # Step 1: Convert to lowercase
    # This ensures 'Python' and 'python' are treated the same
    text = text.lower()

    # Step 2: Remove special characters and numbers
    # [^a-zA-Z\s] means: anything that is NOT a letter or space, remove it
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Step 3: Remove extra whitespace
    # \s+ matches one or more spaces, replace with single space
    text = re.sub(r'\s+', ' ', text)

    # Step 4: Tokenize - split text into individual words
    # word_tokenize splits sentence into list of words
    try:
        tokens = word_tokenize(text)
    except:
        return ""  # Return empty if tokenization fails

    # Step 5: Remove stop words
    # Stop words are common words that don't carry meaning (a, an, the, etc.)
    stop_words = set(stopwords.words('english'))  # Get English stop words list
    # List comprehension: keep only words NOT in stop words
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]  # Also remove very short words

    # Step 6: Lemmatize - convert words to base form
    # Example: "running" becomes "run", "better" becomes "good"
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # Step 7: Join tokens back into a single string
    cleaned_text = ' '.join(tokens)

    return cleaned_text




def extract_skills(text):
    """
    Extracts skills from resume text using:
    - Predefined skill keywords
    - Pattern matching for common skill formats
    - Part-of-speech tagging

    Args:
        text: Cleaned resume text

    Returns:
        List of extracted skills
    """

    # Define a comprehensive list of common skills (you can add more)
    skill_keywords = {
        # Programming & Technical
        'python', 'java', 'javascript', 'sql', 'html', 'css', 'react', 'angular',
        'node.js', 'django', 'flask', 'c++', 'c#', 'ruby', 'php', 'swift',
        'kotlin', 'typescript', 'mongodb', 'postgresql', 'mysql', 'aws', 'azure',
        'docker', 'kubernetes', 'git', 'github', 'linux', 'unix', 'excel',
        'powerpoint', 'word', 'outlook', 'sharepoint', 'sap', 'oracle',

        # HR & Soft Skills
        'recruiting', 'recruitment', 'hiring', 'interviewing', 'onboarding',
        'training', 'development', 'performance management', 'employee relations',
        'compensation', 'benefits', 'payroll', 'hr policies', 'labor law',
        'compliance', 'employee engagement', 'talent acquisition', 'sourcing',
        'screening', 'background check', 'orientation', 'termination',
        'disciplinary', 'fmla', 'ada', 'eeoc', 'workers compensation',
        'communication', 'leadership', 'teamwork', 'problem solving',
        'project management', 'organization', 'time management',

        # Tools & Systems
        'adp', 'kronos', 'people soft', 'workday', 'taleo', 'ultipro',
        'ceridian', 'paychex', 'hris', 'ats', 'linkedin', 'indeed', 'glassdoor',
        'peoplefluent', 'brassring', 'kenexa', 'icims', 'successfactors'
    }

    # Convert text to lowercase for matching
    text_lower = text.lower()

    # Step 1: Find skills by keyword matching
    skills_found = set()  # Using set to avoid duplicates

    # Check each skill keyword if it appears in the text
    for skill in skill_keywords:
        # Check if exact skill word appears (with word boundaries)
        # This prevents matching "hr" from "html" incorrectly
        pattern = r'\b' + re.escape(skill.lower()) + r'\b'
        if re.search(pattern, text_lower):
            skills_found.add(skill)

    # Step 2: Find multi-word skills (like "project management")
    # Look for common skill patterns in the text
    multi_word_patterns = [
        'project management', 'talent acquisition', 'employee relations',
        'performance management', 'workers compensation', 'labor law',
        'human resources', 'background check', 'hris system', 'compensation benefits'
    ]

    for pattern in multi_word_patterns:
        if pattern in text_lower:
            skills_found.add(pattern)

    return list(skills_found)  # Convert set back to list




def calculate_skill_match(resume_skills, required_skills):
    """
    Calculates what percentage of required skills are present in resume

    Args:
        resume_skills: List of skills found in resume
        required_skills: List of skills required for the job

    Returns:
        Match percentage (0-1), list of matched skills, list of missing skills
    """

    if not required_skills:  # If no required skills specified
        return 0.0, [], []

    # Convert to lowercase for case-insensitive matching
    resume_skills_lower = [s.lower() for s in resume_skills]
    required_skills_lower = [s.lower() for s in required_skills]

    # Find which required skills are present in resume
    matched_skills = []
    for i, req_skill in enumerate(required_skills):
        req_lower = req_skill.lower()
        # Check if skill is in resume skills
        if req_lower in resume_skills_lower:
            matched_skills.append(req_skill)
        # Also check if skill appears as substring in any resume skill
        elif any(req_lower in rs for rs in resume_skills_lower):
            matched_skills.append(req_skill)

    # Calculate match percentage (float, not int)
    if len(required_skills) > 0:
        match_score = len(matched_skills) / len(required_skills)
    else:
        match_score = 0.0

    # Find missing skills
    missing_skills = [s for s in required_skills if s not in matched_skills]

    return float(match_score), matched_skills, missing_skills




def match_resume_to_job(job_description, job_required_skills):
    """
    Matches each resume against job description using:
    1. TF-IDF similarity (text-based matching)
    2. Skill-based matching

    Args:
        job_description: Text description of the job role
        job_required_skills: List of required skills for the job

    Returns:
        DataFrame with scores for all candidates
    """

    # Step 1: Clean all resume texts
    print("\n Cleaning resume texts...")
    cleaned_resumes = []
    for idx, row in df.iterrows():  # Loop through each resume
        cleaned = clean_text(row['Resume_str'])
        cleaned_resumes.append(cleaned)
        # Show progress every 500 resumes
        if (idx + 1) % 500 == 0:
            print(f"   Processed {idx + 1}/{len(df)} resumes")

    # Step 2: Extract skills from all resumes
    print(" Extracting skills from resumes...")
    all_skills = []
    for idx, cleaned in enumerate(cleaned_resumes):
        skills = extract_skills(cleaned)
        all_skills.append(skills)
        # Show progress every 500 resumes
        if (idx + 1) % 500 == 0:
            print(f"   Extracted from {idx + 1}/{len(df)} resumes")

    # Step 3: Clean job description
    cleaned_job_desc = clean_text(job_description)

    # Step 4: Create TF-IDF vectors for similarity calculation
    # TF-IDF = Term Frequency - Inverse Document Frequency
    # Converts text to numbers that represent importance of words
    print("📊 Calculating text similarity...")

    # Only use non-empty resumes for vectorization
    valid_indices = [i for i, text in enumerate(cleaned_resumes) if text and len(text) > 10]
    valid_resumes = [cleaned_resumes[i] for i in valid_indices]

    if not valid_resumes:
        print(" Warning: No valid resumes found for comparison")
        return pd.DataFrame()

    # Create vectorizer
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')

    # Combine valid resumes and job description for vectorization
    all_texts = valid_resumes + [cleaned_job_desc]
    tfidf_matrix = vectorizer.fit_transform(all_texts)  # Convert all texts to vectors

    # Separate resume vectors and job description vector
    resume_vectors = tfidf_matrix[:-1]  # All except last (all resumes)
    job_vector = tfidf_matrix[-1]  # Last one (job description)

    # Calculate cosine similarity (measures angle between vectors)
    # Higher similarity = more similar text
    text_similarities = cosine_similarity(resume_vectors, job_vector).flatten()

    # Initialize arrays for all resumes (including invalid ones)
    all_text_similarities = np.zeros(len(df))
    all_skill_matches = np.zeros(len(df))
    all_matched_skills = [[] for _ in range(len(df))]
    all_missing_skills = [[] for _ in range(len(df))]

    # Fill in scores for valid resumes
    for pos, idx in enumerate(valid_indices):
        all_text_similarities[idx] = text_similarities[pos]

    # Step 5: Calculate skill match scores for all resumes
    print(" Calculating skill matches...")
    for idx, skills in enumerate(all_skills):
        match_score, matched, missing = calculate_skill_match(skills, job_required_skills)
        all_skill_matches[idx] = match_score
        all_matched_skills[idx] = matched
        all_missing_skills[idx] = missing

    # Step 6: Combine scores (50% text similarity, 50% skill match)
    # This gives balanced weight to both content and skills
    final_scores = (all_text_similarities * 0.5) + (all_skill_matches * 0.5)

    # Step 7: Create results DataFrame
    results = pd.DataFrame({
        'ID': df['ID'],
        'Category': df['Category'],
        'Text_Similarity': all_text_similarities,
        'Skill_Match': all_skill_matches,
        'Final_Score': final_scores,
        'Skills_Found': all_skills,
        'Matched_Required_Skills': all_matched_skills,
        'Missing_Skills': all_missing_skills,
        'Resume_Text_Preview': df['Resume_str'].fillna('').astype(str).str[:200]  # First 200 chars
    })

    # Sort by final score (highest first)
    results = results.sort_values('Final_Score', ascending=False).reset_index(drop=True)

    return results




# Define job description (you can customize this)
job_description = """
We are looking for an HR Manager with strong experience in:
- Employee relations and conflict resolution
- Recruitment and talent acquisition
- Performance management and employee development
- Benefits administration and compensation
- HR policies and compliance
- Training and onboarding
- Strong communication and leadership skills

The ideal candidate should have experience with HRIS systems and be familiar with labor laws.
"""

# Define required skills for this job
required_skills = [
    'employee relations', 'recruiting', 'recruitment', 'talent acquisition',
    'performance management', 'compensation', 'benefits', 'hr policies',
    'compliance', 'training', 'onboarding', 'communication', 'leadership',
    'labor law', 'hris', 'payroll'
]

# Run the screening system

print("🎯 SCREENING RESUMES FOR HR MANAGER POSITION")

print(f"\n Job Required Skills ({len(required_skills)} total):")
print(f"   {', '.join(required_skills)}")

# Match all resumes to job
results = match_resume_to_job(job_description, required_skills)

if len(results) == 0:
    print("\n No valid resumes found. Please check your data.")
    exit()




print("TOP 10 CANDIDATES FOR HR MANAGER POSITION")


# Show top 10 candidates
for rank in range(min(10, len(results))):
    row = results.iloc[rank]
    
    print(f"🎖 Rank #{rank + 1}")
    print(f" Final Score: {row['Final_Score']:.2%}")
    print(f" Text Similarity: {row['Text_Similarity']:.2%}")
    print(f" Skill Match: {row['Skill_Match']:.2%}")
    print(f"Category: {row['Category']}")
    print(f" Skills Found ({len(row['Skills_Found'])} total):")
    if row['Skills_Found']:
        print(f"   {', '.join(row['Skills_Found'][:20])}")
        if len(row['Skills_Found']) > 20:
            print(f"   ... and {len(row['Skills_Found']) - 20} more")
    else:
        print("   No skills detected")

    print(f" Matched Required Skills ({len(row['Matched_Required_Skills'])}):")
    if row['Matched_Required_Skills']:
        print(f"   {', '.join(row['Matched_Required_Skills'][:10])}")
    else:
        print("   No required skills matched")

    print(f" Missing Required Skills ({len(row['Missing_Skills'])}):")
    if row['Missing_Skills']:
        print(f"   {', '.join(row['Missing_Skills'][:10])}")
    else:
        print("   None - perfect match!")

    print(f" Resume Preview: {row['Resume_Text_Preview'][:150]}...")




print(" SKILL GAP ANALYSIS")


# Calculate overall statistics
all_missing_skills = []
for missing in results['Missing_Skills']:
    all_missing_skills.extend(missing)

# Find most commonly missing skills
from collections import Counter

if all_missing_skills:
    missing_skill_counts = Counter(all_missing_skills)
    print("\n Most Commonly Missing Skills (across all candidates):")
    for skill, count in missing_skill_counts.most_common(10):
        percentage = (count / len(results)) * 100
        print(f"   - {skill}: missing in {percentage:.1f}% of candidates")
else:
    print("\n No missing skills detected across all candidates!")



# Save results to CSV file for further analysis
# Convert list columns to strings for CSV export
results_export = results.copy()
results_export['Skills_Found'] = results_export['Skills_Found'].apply(lambda x: ', '.join(x) if x else '')
results_export['Matched_Required_Skills'] = results_export['Matched_Required_Skills'].apply(
    lambda x: ', '.join(x) if x else '')
results_export['Missing_Skills'] = results_export['Missing_Skills'].apply(lambda x: ', '.join(x) if x else '')

results_export.to_csv('screening_results.csv', index=False)
print("\nResults saved to 'screening_results.csv'")

# Create a summary file with top candidates
top_10_summary = results.head(10)[['ID', 'Category', 'Final_Score', 'Matched_Required_Skills', 'Missing_Skills']]
top_10_summary.to_csv('top_10_candidates.csv', index=False)
print("Top 10 candidates saved to 'top_10_candidates.csv'")

# Create a simple text report
with open('candidate_report.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 60 + "\n")
    f.write("RESUME SCREENING SYSTEM - CANDIDATE REPORT\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Total candidates screened: {len(results)}\n")
    f.write(f"Job role: HR Manager\n\n")

    f.write("TOP 5 CANDIDATES:\n")
    f.write("-" * 40 + "\n")

    for rank in range(min(5, len(results))):
        row = results.iloc[rank]
        f.write(f"\n{rank + 1}. Candidate ID: {row['ID']}\n")
        f.write(f"   Overall Score: {row['Final_Score']:.2%}\n")
        f.write(f"   Category: {row['Category']}\n")
        f.write(f"   Matched Skills: {len(row['Matched_Required_Skills'])}/{len(required_skills)}\n")
        if row['Missing_Skills']:
            f.write(f"   Needs Improvement: {', '.join(row['Missing_Skills'][:5])}\n")

print("Detailed report saved to 'candidate_report.txt'")


print("SCREENING COMPLETE")
#  summary statistics
print(f" Summary Statistics:")
print(f"   - Average score: {results['Final_Score'].mean():.2%}")
print(f"   - Top score: {results['Final_Score'].max():.2%}")
print(f"   - Candidates above 50%: {len(results[results['Final_Score'] > 0.5])}")
print(f"   - Candidates above 70%: {len(results[results['Final_Score'] > 0.7])}")