# Resume Screening System

An automated candidate ranking system that evaluates resumes against specific job descriptions using NLP (Natural Language Processing) and machine learning techniques.

## Overview

This system automates the initial stage of recruitment by ranking candidates based on two primary metrics:
1. **TF-IDF Similarity**: Measures the textual relevance between the resume content and the job description.
2. **Skill-Based Matching**: Directly compares extracted candidate skills against a list of required technical and soft skills.

The final score is a weighted average (50/50) of these two metrics, providing a balanced view of both general experience and specific expertise.

## Features

* **Text Preprocessing**: Automated cleaning including lowercase conversion, removal of special characters/numbers, tokenization, stop-word removal, and lemmatization.
* **Skill Extraction**: Uses keyword matching and pattern recognition to identify technical skills, HR tools, and soft skills.
* **Ranking Algorithm**: Utilizes Cosine Similarity and TF-IDF vectorization to determine the "closeness" of a resume to a job post.
* **Gap Analysis**: Identifies which required skills are missing across the candidate pool to help recruiters adjust job requirements or targeting.
* **Exportable Reports**: Automatically generates CSV results, a Top 10 list, and a detailed text-based summary report.

## Requirements

* Python 3.x
* `Resume.csv` (Dataset containing columns: ID, Resume_str, Category)
* Required Libraries:
    * pandas
    * numpy
    * nltk
    * scikit-learn

## Usage

1. Place your `Resume.csv` in the root directory.
2. Configure the `job_description` and `required_skills` variables in the script.
3. Run the script:
   ```bash
   python resume_screener.py
