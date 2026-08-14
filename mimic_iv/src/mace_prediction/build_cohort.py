import numpy as np
import pandas as pd


def extract_mace_labels(icds, death_status):

    # ==========================================
    # 1. Load Data
    # ==========================================
    print("Loading datasets...")
    # In MIMIC-IV v2.2+, admissions/diagnoses are in 'hosp' and patients is in 'core'.
    diag_df = pd.read_csv(icds)
    adm_df = pd.read_csv(death_status, usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime', 'deathtime'])

    # Standardize formats
    diag_df['icd_code'] = diag_df['icd_code'].astype(str).str.upper()
    adm_df['admittime'] = pd.to_datetime(adm_df['admittime'])
    adm_df['dischtime'] = pd.to_datetime(adm_df['dischtime'])
    adm_df['deathtime'] = pd.to_datetime(adm_df['deathtime'])
    adm_df['is_dead'] = adm_df['deathtime'].notna()

    # Merge diagnoses with admission info
    df = pd.merge(diag_df, adm_df, on=['subject_id', 'hadm_id'], how='inner')

    # ==========================================
    # 2. Define AMI and Stroke Masks
    # ==========================================
    # AMI: ICD-10 (I21, I22) | ICD-9 (410)
    icd10_ami = (df['icd_version'] == 10) & df['icd_code'].str.startswith(('I21', 'I22'))
    icd9_ami  = (df['icd_version'] == 9)  & df['icd_code'].str.startswith('410')
    df['is_ami'] = icd10_ami | icd9_ami

    # Stroke: ICD-10 (I60-I64) | ICD-9 (430, 431, 436, and specific 433.x1/434.x1)
    icd10_stroke = (df['icd_version'] == 10) & df['icd_code'].str.startswith(('I60', 'I61', 'I62', 'I63', 'I64'))
    icd9_stroke_basic = (df['icd_version'] == 9) & df['icd_code'].str.startswith(('430', '431', '436'))
    icd9_stroke_complex = (
        (df['icd_version'] == 9) & 
        df['icd_code'].str.startswith(('433', '434')) & 
        df['icd_code'].str.endswith('1') & 
        (df['icd_code'].str.len() == 5)
    )
    df['is_stroke'] = icd10_stroke | icd9_stroke_basic | icd9_stroke_complex

    # ==========================================
    # 3. Define Cardiovascular Death Mask
    # ==========================================
    # A primary diagnosis (seq_num == 1) of the circulatory system
    # ICD-10 CV codes start with 'I'
    is_cv_icd10 = (df['icd_version'] == 10) & df['icd_code'].str.startswith('I')

    # ICD-9 CV codes are between 390 and 459. We use a regex match for efficiency.
    is_cv_icd9 = (df['icd_version'] == 9) & df['icd_code'].str.match(r'^(39[0-9]|4[0-5][0-9])')

    is_primary_cv = (df['seq_num'] == 1) & (is_cv_icd10 | is_cv_icd9)

    # Cardiovascular Death = Primary CV Diagnosis + Patient Died during admission
    df['is_cv_death'] = is_primary_cv & df['is_dead']

    # ==========================================
    # 4. Aggregate to Admission-Level Ground Truth
    # ==========================================
    # A single admission has many diagnosis rows. We want to know if ANY row triggered a MACE.
    print("Aggregating to admission level...")

    # Group by admission and take the maximum (boolean OR) of our flags
    # admission_labels = df.groupby(['subject_id', 'hadm_id', 'admittime', 'dischtime', 'deathtime']).agg(
    #     has_ami=('is_ami', 'max'),
    #     has_stroke=('is_stroke', 'max'),
    #     has_cv_death=('is_cv_death', 'max')
    # ).reset_index()

    # REVISED LOGIC: Group ONLY by identity, aggregate the timestamps using 'first'
    admission_labels = df.groupby(['subject_id', 'hadm_id']).agg(
        admittime=('admittime', 'first'),
        dischtime=('dischtime', 'first'),
        deathtime=('deathtime', 'first'),
        has_ami=('is_ami', 'max'),
        has_stroke=('is_stroke', 'max'),
        has_cv_death=('is_cv_death', 'max')
    ).reset_index()

    # Create the final Composite MACE Label (1 if any of the 3 events occurred, 0 otherwise)
    admission_labels['mace_label'] = (
        admission_labels['has_ami'] | 
        admission_labels['has_stroke'] | 
        admission_labels['has_cv_death']
    ).astype(int)

    # Store all triggered MACE types per admission, e.g. "AMI|Stroke".
    admission_labels['mace_type'] = 'None'
    has_any = admission_labels['mace_label'] == 1
    admission_labels.loc[has_any, 'mace_type'] = admission_labels.loc[has_any].apply(
        lambda row: '|'.join(
            [
                name
                for cond, name in (
                    (row['has_cv_death'], 'CV_Death'),
                    (row['has_ami'], 'AMI'),
                    (row['has_stroke'], 'Stroke'),
                )
                if cond
            ]
        ),
        axis=1,
    )

    # ==========================================
    # 5. Output Results
    # ==========================================
    print(f"Total Admissions processed: {len(admission_labels)}")
    print(f"Total MACE events found: {admission_labels['mace_label'].sum()}")
    print("\nBreakdown of MACE types:")
    print(admission_labels[admission_labels['mace_label'] == 1]['mace_type'].value_counts())

    # Save to CSV for the next step of your pipeline
    admission_labels.to_csv('mimic_iv/mimic_mace_cohort.csv', index=False)
    print("\nSaved cohort to mimic_iv/mimic_mace_cohort.csv")


if __name__ == "__main__":

    icds_path = 'hosp/diagnoses_icd.csv'
    death_status_path = 'hosp/admissions.csv'  
    print('test')
    exit()
    extract_mace_labels(icds_path, death_status_path)