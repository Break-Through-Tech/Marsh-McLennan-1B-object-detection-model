# Marsh McLennan Object Detection Model

### 👥 **Team Members**
---

| Name                  | GitHub Handle | Contribution                                                             |
|-----------------------|---------------|---------------------------------------------------------------------|
| Fadhili Mboya         | @fadhili02             |                 |
| Gnana Varshita Chakka | @gc832        |                 |
| Kritin Ganesh         | @CactusKritin7220             |                 |
| Lizeth Fernandez      | @lfern101     | Project planning, exploratory data analysis, NLP model development and optimization, object extraction improvements, model evaluation, error analysis, documentation, and final presentation.                  |
| Shiu Wong             | @sueywong             |                 |

---

## 🎯 **Project Highlights**

- Developed an NLP-based system to identify physical objects involved in injury narratives.
- Analyzed 410,201 emergency department injury reports from the 2025 CPSC NEISS dataset.
- Combined rule-based NLP techniques using spaCy with machine learning classification.
- Manually labeled injury narratives to evaluate model performance.
- Compared four object extraction approaches using precision, recall, and Micro F1.
- Achieved a Micro F1 score of 84.8%, improving upon the revised rule-based baseline by 13.1 percentage points.
- Explored applications in general liability analysis, workplace safety, and loss prevention for Marsh McLennan.

---

## 👩🏽‍💻 **Setup and Installation**
  
### Clone the repository

```bash
git clone https://github.com/Break-Through-Tech/Marsh-McLennan-1B-object-detection-model.git
cd Marsh-McLennan-1B-object-detection-model
```
---

### Install dependencies
```bash
pip install -r requirements.txt
```

### Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.9 | Primary programming language |
| pandas | Data manipulation and preprocessing |
| openpyxl | Excel dataset processing |
| spaCy | Linguistic analysis, noun extraction, and rule-based NLP |
| scikit-learn | TF-IDF vectorization and logistic regression |
| Git & GitHub | Version control and collaboration |
| Google Sheets | Manual data labeling |

### Dataset
Our team used the 2025 CPSC NEISS dataset across all incident locations, containing 410,201 emergency department injury records.
The dataset can be downloaded from:
https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data 

Place the downloaded Excel file in:
data/neiss2025.xlsx 

Run the data exploration/cleaning script
```bash
python data/data_cleaning.py
```
This script currently creates a column inventory that helps us understand the structure of the NEISS dataset before preprocessing.

## 🏗️ **Project Overview**

**Describe:**

This project is part of the Break Through Tech AI Studio Fall 2026 program in partnership with Marsh McLennan. 

Our team developed a Natural Language Processing (NLP) system that identifies physical objects involved in accident and injury narratives. The system combines rule-based extraction with machine learning classification to identify relevant objects within unstructured text. For example, given the narrative "Patient fell off a bunk bed and injured their head," the system identifies "bunk bed" as the object involved in the injury. Using the 2025 CPSC NEISS dataset, we explored how automated object extraction could help Marsh McLennan analysts identify recurring hazards, reduce manual review, and support general liability and loss prevention efforts.

---
## 📊 **Exploratory Data Analysis (EDA)**

Our team analyzed the 2025 National Electronic Injury Surveillance System
(NEISS) dataset, which contains 410,201 emergency department injury
records across the United States.

Each record represents an individual injury report containing a short
narrative describing the incident, associated product codes, demographic
information, and other injury-related fields.

### Key Findings

- Injury narratives frequently contain medical abbreviations, incomplete
  sentences, and inconsistent formatting.
- Individual narratives can mention multiple objects, making it difficult
  to determine which objects directly contributed to an injury.
- Some narratives contain redacted or truncated information that limits
  object extraction.
- Common household objects occur more frequently than specialized
  industrial equipment.
- The dataset contained relatively few industrial injury cases, making
  it better suited to Marsh McLennan's general liability applications
  than workers' compensation analysis.

### Data Quality Summary

| Category | Number of Records | Percentage |
|---|---:|---:|
| Total Records | 410,201 | 100% |
| Clean / Unflagged | ~397,000 | 96.8% |
| Redacted Narratives | 13,145 | 3.2% |
| Truncated Narratives | 168 | 0.04% |
| Near-Empty Narratives | 2 | <0.01% |

### Data Quality Visualization

![Breakdown of Flagged and Unflagged NEISS Injury Reports](images/data_quality.png)

---

## 🧹 **Data Cleaning and Preprocessing**

Our preprocessing pipeline was designed to preserve relevant injury
information while reducing noise that could interfere with object
extraction.

The following preprocessing steps were implemented:

1. **Data Preservation:** Retained all 410,201 original records and
   flagged potential data quality issues.

2. **Data Quality Identification:** Identified truncated narratives,
   redacted information, near-empty descriptions, and duplicate records.

3. **Metadata Removal:** Removed age, sex, and diagnosis information
   from narratives to reduce irrelevant information and potential bias.

4. **Duplicate Grouping:** Assigned duplicate group identifiers to
   prevent identical narratives from appearing across training,
   validation, and testing splits.

5. **Labeling Preparation:** Excluded empty and redacted narratives
   from the manual labeling sample.

### Example of Narrative Preprocessing

**Original Narrative**

> 5YOM FELL OFF OF A BUNK BED ABOUT 5 FEET ONTO HEAD.
> DX: CLOSED HEAD INJURY

**Cleaned Narrative**

> FELL OFF OF A BUNK BED ABOUT 5 FEET ONTO HEAD.

**Expected Object:** Bunk bed

The cleaned narrative preserves the object and its involvement in the
incident while removing unnecessary medical and demographic information.

## 🏷️ **Data Labeling**

Our team randomly sampled 200 eligible injury narratives for manual
labeling to establish a reference dataset for model evaluation.

We defined a relevant object as a physical item directly involved in
an injury, including objects that a person fell from, collided with,
cut themselves with, or swallowed.

Objects mentioned incidentally without contributing to the injury
were excluded.

### Labeling Examples

| Injury Narrative | Expected Object | Reasoning |
|---|---|---|
| Fell off a bunk bed onto head | Bunk bed | Object the individual fell from |
| Cut finger on a knife | Knife | Object responsible for the injury |
| Back pain after lifting at the gym | None | No specific physical object identified |

The manually labeled dataset allowed us to compare model predictions
against human annotations and identify recurring extraction errors.

## 🧠 **Model Development**

Our team developed a hybrid NLP pipeline that combines rule-based
object extraction with machine learning classification.

### Rule-Based Object Extraction

We used spaCy to analyze injury narratives and identify nouns and
noun phrases associated with injury-related actions.

Handwritten rules were developed and refined to:

- Identify multiple objects within a single narrative.
- Recognize multi-word objects such as "boiling water" and "hot tub."
- Reduce false positives caused by unrelated objects.
- Exclude irrelevant medical and contextual information.

### Machine Learning Classification

We explored TF-IDF vectorization and logistic regression to identify
relevant objects that the rule-based system initially missed.

The classifier evaluated additional candidate objects using patterns
learned from manually labeled narratives.

### Model Variants

We evaluated four different approaches:

- **Revised Rules:** A rule-based baseline using refined extraction rules.
- **Span Hybrid:** A hybrid approach operating on candidate text spans.
- **Candidate-Rescue Hybrid:** A classifier-assisted approach that
  identifies relevant objects missed by the initial extraction rules.
- **Combined Hybrid:** A combined approach designed to increase
  object detection coverage.

### Model Refinement

We reviewed incorrect predictions, identified recurring errors,
and adjusted extraction rules to improve performance on ambiguous
and multi-object narratives.

---

## 📈 **Results & Key Findings**

We evaluated four model variants to determine which approach provided
the best balance between identifying relevant objects and minimizing
incorrect predictions.

### Evaluation Metrics

- **Precision:** The proportion of predicted objects that were correct.
- **Recall:** The proportion of relevant objects successfully identified.
- **Micro F1:** The harmonic mean of precision and recall calculated
  across all object predictions.
- **Exact Match Accuracy:** The percentage of narratives where the
  complete set of predicted objects matched the expected objects.

### Model Performance

| Model | Precision | Recall | Micro F1 |
|---|---:|---:|---:|
| Revised Rules | **88.6%** | 60.3% | 71.7% |
| Span Hybrid | 77.6% | 77.6% | 77.6% |
| Candidate-Rescue Hybrid | 86.7% | 83.1% | **84.8%** |
| Combined Hybrid | 83.3% | **84.5%** | 83.9% |

### Model Performance Improvements

![November 7 Branch vs. Improved Hybrid](images/model_improvements.png)

### Key Findings

- The Candidate-Rescue Hybrid achieved the highest Micro F1 score
  of 84.8%.
- Adding machine learning classification improved Micro F1 by
  13.1 percentage points over the revised rule-based baseline.
- The Revised Rules model achieved the highest precision but
  missed a substantial number of relevant objects.
- The Combined Hybrid achieved the highest recall while producing
  more false positives than the Candidate-Rescue Hybrid.
- The Candidate-Rescue Hybrid provided the strongest overall
  balance between precision and recall.

These results demonstrate the effectiveness of combining linguistic
rules with machine learning for injury-related object extraction.


## ⚠️ **Challenges and Limitations**

### Domain Differences

The NEISS dataset primarily contains consumer-related emergency
department reports. Corporate insurance claims may contain different
terminology, reporting structures, and injury circumstances, limiting
the generalizability of our results.

### Noisy and Unstructured Text

Medical abbreviations, spelling errors, incomplete sentences, and
inconsistent formatting made object extraction difficult.

### Multi-Object Ambiguity

Some narratives mention several physical objects, making it challenging
to distinguish objects directly involved in an injury from objects
included as background information.

### Class Imbalance

Common objects such as stairs and chairs appear more frequently than
specialized workplace equipment, limiting the model's exposure to
less common object categories.

### Limited Labeled Data

Manual labeling required significant time and effort. The relatively
small labeled sample limited our ability to evaluate performance
across the full range of injury scenarios.

## 💡 **Lessons Learned**

- Data preprocessing significantly influenced extraction quality.
- Combining rule-based NLP with machine learning improved overall
  model performance.
- Separating object extraction and classification made it easier
  to identify and troubleshoot errors.
- Evaluating multiple metrics helped us understand the trade-offs
  between precision, recall, and complete prediction accuracy.
- Reviewing individual prediction errors helped guide model improvements.
---

## 🚀 **Next Steps**

Future improvements to the project include:

- Collaborating with Marsh McLennan analysts to evaluate the
  practical usefulness of extracted objects.
- Comparing model predictions with objects independently identified
  by insurance analysts.
- Expanding the manually labeled dataset to include more diverse
  injury scenarios.
- Improving extraction accuracy for ambiguous and multi-object
  narratives.
- Identifying reports that would benefit from additional human review.
- Further evaluating model performance across different insurance
  reporting environments.

The long-term goal is to reduce manual review while maintaining
accuracy and helping analysts identify recurring hazards and
opportunities for loss prevention.

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** 

- U.S. Consumer Product Safety Commission. [**National Electronic Injury Surveillance System (NEISS) Injury Data**](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data)

- spaCy. [**spaCy 101: Everything You Need to Know**](https://spacy.io/usage/spacy-101)

- Natural Language Toolkit (NLTK). [**NLTK Documentation**](https://www.nltk.org/)

- scikit-learn. [**Machine Learning in Python Documentation**](https://scikit-learn.org/stable/)

- pandas. [**Python Data Analysis Library Documentation**](https://pandas.pydata.org/docs/)

- scikit-learn. [**Logistic Regression**](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

- scikit-learn. [**TF-IDF Vectorization (TfidfVectorizer)**](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)

---

## 🙏 **Acknowledgements** 

Thank you to our Challenge Advisor, Kamraan Kamal (Marsh McLennan), and our AI Studio Coach, Ayush Amberkar.
