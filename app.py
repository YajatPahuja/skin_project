import streamlit as st
import numpy as np
import pandas as pd
import polars as pl
import joblib
import re

from matplotlib import pyplot as plt

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="ISIC 2024 – Full Metadata Model (Manual Input)",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 ISIC Skin Lesion Detection – Manual 202-Feature Pipeline")
st.write(
    "Enter all required metadata values manually. "
    "The app will rebuild **all** engineered, per-patient, and one-hot features and "
    "run predictions with your trained LightGBM pipeline.\n\n"
    "**Note:** For a single manual lesion, patient-level features are approximated as:\n"
    "- `count_per_patient = 1`\n"
    "- `tbp_lv_areaMM2_patient = tbp_lv_areaMM2`\n"
    "- `tbp_lv_areaMM2_bp = tbp_lv_areaMM2`\n"
    "- all `*_patient_norm = 0` (single-sample z-norm)"
)

# =========================================================
# GLOBAL CONSTANTS (same as training)
# =========================================================

err = 1e-5
id_col = "isic_id"
group_col = "patient_id"

num_cols = [
    "age_approx",
    "clin_size_long_diam_mm",
    "tbp_lv_A",
    "tbp_lv_Aext",
    "tbp_lv_B",
    "tbp_lv_Bext",
    "tbp_lv_C",
    "tbp_lv_Cext",
    "tbp_lv_H",
    "tbp_lv_Hext",
    "tbp_lv_L",
    "tbp_lv_Lext",
    "tbp_lv_areaMM2",
    "tbp_lv_area_perim_ratio",
    "tbp_lv_color_std_mean",
    "tbp_lv_deltaA",
    "tbp_lv_deltaB",
    "tbp_lv_deltaL",
    "tbp_lv_deltaLB",
    "tbp_lv_deltaLBnorm",
    "tbp_lv_eccentricity",
    "tbp_lv_minorAxisMM",
    "tbp_lv_nevi_confidence",
    "tbp_lv_norm_border",
    "tbp_lv_norm_color",
    "tbp_lv_perimeterMM",
    "tbp_lv_radial_color_std_max",
    "tbp_lv_stdL",
    "tbp_lv_stdLExt",
    "tbp_lv_symm_2axis",
    "tbp_lv_symm_2axis_angle",
    "tbp_lv_x",
    "tbp_lv_y",
    "tbp_lv_z",
]

new_num_cols = [
    "lesion_size_ratio",
    "lesion_shape_index",
    "hue_contrast",
    "luminance_contrast",
    "lesion_color_difference",
    "border_complexity",
    "color_uniformity",
    "position_distance_3d",
    "perimeter_to_area_ratio",
    "area_to_perimeter_ratio",
    "lesion_visibility_score",
    "symmetry_border_consistency",
    "consistency_symmetry_border",
    "color_consistency",
    "consistency_color",
    "size_age_interaction",
    "hue_color_std_interaction",
    "lesion_severity_index",
    "shape_complexity_index",
    "color_contrast_index",
    "log_lesion_area",
    "normalized_lesion_size",
    "mean_hue_difference",
    "std_dev_contrast",
    "color_shape_composite_index",
    "lesion_orientation_3d",
    "overall_color_difference",
    "symmetry_perimeter_interaction",
    "comprehensive_lesion_index",
    "color_variance_ratio",
    "border_color_interaction",
    "border_color_interaction_2",
    "size_color_contrast_ratio",
    "age_normalized_nevi_confidence",
    "age_normalized_nevi_confidence_2",
    "color_asymmetry_index",
    "volume_approximation_3d",
    "color_range",
    "shape_color_consistency",
    "border_length_ratio",
    "age_size_symmetry_index",
    "index_age_size_symmetry",
]

# ORIGINAL raw categorical columns (before one-hot)
RAW_CAT_COLS = [
    "sex",
    "anatom_site_general",
    "tbp_tile_type",
    "tbp_lv_location",
    "tbp_lv_location_simple",
    "attribution",
]

# special & norm cols (counts only used for sanity prints; model.feature_names_in_ is the truth)
norm_cols = [f"{col}_patient_norm" for col in num_cols + new_num_cols]
special_cols = ["count_per_patient", "tbp_lv_areaMM2_patient", "tbp_lv_areaMM2_bp"]


# =========================================================
# FEATURE ENGINEERING – SAME AS TRAINING (batches)
# =========================================================

def first_batch(df: pl.DataFrame) -> pl.DataFrame:
    lesion_size_ratio = (
        (pl.col("tbp_lv_minorAxisMM") / pl.col("clin_size_long_diam_mm"))
        .alias("lesion_size_ratio")
    )
    lesion_shape_index = (
        (pl.col("tbp_lv_areaMM2") / (pl.col("tbp_lv_perimeterMM") ** 2))
        .alias("lesion_shape_index")
    )
    hue_contrast = (
        (pl.col("tbp_lv_H") - pl.col("tbp_lv_Hext")).abs().alias("hue_contrast")
    )
    luminance_contrast = (
        (pl.col("tbp_lv_L") - pl.col("tbp_lv_Lext")).abs().alias("luminance_contrast")
    )
    lesion_color_difference = (
        (
            pl.col("tbp_lv_deltaA") ** 2
            + pl.col("tbp_lv_deltaB") ** 2
            + pl.col("tbp_lv_deltaL") ** 2
        )
        .sqrt()
        .alias("lesion_color_difference")
    )
    border_complexity = (
        (pl.col("tbp_lv_norm_border") + pl.col("tbp_lv_symm_2axis"))
        .alias("border_complexity")
    )
    color_uniformity = (
        (
            pl.col("tbp_lv_color_std_mean")
            / (pl.col("tbp_lv_radial_color_std_max") + err)
        ).alias("color_uniformity")
    )

    df = df.with_columns(
        [
            lesion_size_ratio,
            lesion_shape_index,
            hue_contrast,
            luminance_contrast,
            lesion_color_difference,
            border_complexity,
            color_uniformity,
        ]
    )
    return df


def second_batch(df: pl.DataFrame) -> pl.DataFrame:
    position_distance_3d = (
        (pl.col("tbp_lv_x") ** 2 + pl.col("tbp_lv_y") ** 2 + pl.col("tbp_lv_z") ** 2)
        .sqrt()
        .alias("position_distance_3d")
    )
    perimeter_to_area_ratio = (
        (pl.col("tbp_lv_perimeterMM") / pl.col("tbp_lv_areaMM2")).alias(
            "perimeter_to_area_ratio"
        )
    )
    lesion_visibility_score = (
        (pl.col("tbp_lv_deltaLBnorm") + pl.col("tbp_lv_norm_color")).alias(
            "lesion_visibility_score"
        )
    )
    symmetry_border_consistency = (
        (pl.col("tbp_lv_symm_2axis") * pl.col("tbp_lv_norm_border")).alias(
            "symmetry_border_consistency"
        )
    )
    consistency_symmetry_border = (
        pl.col("tbp_lv_symm_2axis")
        * pl.col("tbp_lv_norm_border")
        / (
            pl.col("tbp_lv_symm_2axis") + pl.col("tbp_lv_norm_border") + err
        )
    ).alias("consistency_symmetry_border")
    color_consistency = (
        (pl.col("tbp_lv_stdL") / pl.col("tbp_lv_Lext")).alias("color_consistency")
    )
    consistency_color = (
        pl.col("tbp_lv_stdL")
        * pl.col("tbp_lv_Lext")
        / (pl.col("tbp_lv_stdL") + pl.col("tbp_lv_Lext") + err)
    ).alias("consistency_color")

    df = df.with_columns(
        [
            position_distance_3d,
            perimeter_to_area_ratio,
            lesion_visibility_score,
            symmetry_border_consistency,
            consistency_symmetry_border,
            color_consistency,
            consistency_color,
        ]
    )
    return df


def third_batch(df: pl.DataFrame) -> pl.DataFrame:
    size_age_interaction = (
        (pl.col("clin_size_long_diam_mm") * pl.col("age_approx")).alias(
            "size_age_interaction"
        )
    )
    hue_color_std_interaction = (
        (pl.col("tbp_lv_H") * pl.col("tbp_lv_color_std_mean")).alias(
            "hue_color_std_interaction"
        )
    )
    lesion_severity_index = (
        (
            pl.col("tbp_lv_norm_border")
            + pl.col("tbp_lv_norm_color")
            + pl.col("tbp_lv_eccentricity")
        )
        / 3
    ).alias("lesion_severity_index")
    shape_complexity_index = (
        (pl.col("border_complexity") + pl.col("lesion_shape_index")).alias(
            "shape_complexity_index"
        )
    )
    color_contrast_index = (
        pl.col("tbp_lv_deltaA")
        + pl.col("tbp_lv_deltaB")
        + pl.col("tbp_lv_deltaL")
        + pl.col("tbp_lv_deltaLBnorm")
    ).alias("color_contrast_index")
    symmetry_perimeter_interaction = (
        (pl.col("tbp_lv_symm_2axis") * pl.col("tbp_lv_perimeterMM")).alias(
            "symmetry_perimeter_interaction"
        )
    )
    comprehensive_lesion_index = (
        pl.col("tbp_lv_area_perim_ratio")
        + pl.col("tbp_lv_eccentricity")
        + pl.col("tbp_lv_norm_color")
        + pl.col("tbp_lv_symm_2axis")
    ) / 4
    comprehensive_lesion_index = comprehensive_lesion_index.alias(
        "comprehensive_lesion_index"
    )

    df = df.with_columns(
        [
            size_age_interaction,
            hue_color_std_interaction,
            lesion_severity_index,
            shape_complexity_index,
            color_contrast_index,
            symmetry_perimeter_interaction,
            comprehensive_lesion_index,
        ]
    )
    return df


def fourth_batch(df: pl.DataFrame) -> pl.DataFrame:
    log_lesion_area = (pl.col("tbp_lv_areaMM2") + 1).log().alias("log_lesion_area")
    normalized_lesion_size = (
        pl.col("clin_size_long_diam_mm") / (pl.col("age_approx") + err)
    ).alias("normalized_lesion_size")
    mean_hue_difference = (
        (pl.col("tbp_lv_H") + pl.col("tbp_lv_Hext")) / 2
    ).alias("mean_hue_difference")
    std_dev_contrast = (
        (
            pl.col("tbp_lv_deltaA") ** 2
            + pl.col("tbp_lv_deltaB") ** 2
            + pl.col("tbp_lv_deltaL") ** 2
        )
        / 3
    ).sqrt().alias("std_dev_contrast")
    color_shape_composite_index = (
        pl.col("tbp_lv_color_std_mean")
        + pl.col("tbp_lv_area_perim_ratio")
        + pl.col("tbp_lv_symm_2axis")
    ) / 3
    color_shape_composite_index = color_shape_composite_index.alias(
        "color_shape_composite_index"
    )
    lesion_orientation_3d = pl.arctan2(pl.col("tbp_lv_y"), pl.col("tbp_lv_x")).alias(
        "lesion_orientation_3d"
    )
    area_to_perimeter_ratio = (
        (pl.col("tbp_lv_areaMM2") / pl.col("tbp_lv_perimeterMM")).alias(
            "area_to_perimeter_ratio"
        )
    )

    df = df.with_columns(
        [
            log_lesion_area,
            normalized_lesion_size,
            mean_hue_difference,
            std_dev_contrast,
            color_shape_composite_index,
            lesion_orientation_3d,
            area_to_perimeter_ratio,
        ]
    )
    return df


def fifth_batch(df: pl.DataFrame) -> pl.DataFrame:
    overall_color_difference = (
        (pl.col("tbp_lv_deltaA") + pl.col("tbp_lv_deltaB") + pl.col("tbp_lv_deltaL"))
        / 3
    ).alias("overall_color_difference")
    color_variance_ratio = (
        pl.col("tbp_lv_color_std_mean")
        / (pl.col("tbp_lv_stdLExt") + err)
    ).alias("color_variance_ratio")
    border_color_interaction = (
        pl.col("tbp_lv_norm_border") * pl.col("tbp_lv_norm_color")
    ).alias("border_color_interaction")
    border_color_interaction_2 = (
        pl.col("tbp_lv_norm_border")
        * pl.col("tbp_lv_norm_color")
        / (pl.col("tbp_lv_norm_border") + pl.col("tbp_lv_norm_color") + err)
    ).alias("border_color_interaction_2")
    size_color_contrast_ratio = (
        pl.col("clin_size_long_diam_mm") / (pl.col("tbp_lv_deltaLBnorm") + err)
    ).alias("size_color_contrast_ratio")
    age_normalized_nevi_confidence = (
        pl.col("tbp_lv_nevi_confidence") / (pl.col("age_approx") + err)
    ).alias("age_normalized_nevi_confidence")
    age_normalized_nevi_confidence_2 = (
        (pl.col("clin_size_long_diam_mm") ** 2 + pl.col("age_approx") ** 2)
        .sqrt()
        .alias("age_normalized_nevi_confidence_2")
    )

    df = df.with_columns(
        [
            overall_color_difference,
            color_variance_ratio,
            border_color_interaction,
            border_color_interaction_2,
            size_color_contrast_ratio,
            age_normalized_nevi_confidence,
            age_normalized_nevi_confidence_2,
        ]
    )
    return df


def sixth_batch(df: pl.DataFrame) -> pl.DataFrame:
    color_asymmetry_index = (
        pl.col("tbp_lv_radial_color_std_max") * pl.col("tbp_lv_symm_2axis")
    ).alias("color_asymmetry_index")
    volume_approximation_3d = (
        pl.col("tbp_lv_areaMM2")
        * (pl.col("tbp_lv_x") ** 2 + pl.col("tbp_lv_y") ** 2 + pl.col("tbp_lv_z") ** 2)
        .sqrt()
    ).alias("volume_approximation_3d")
    color_range = (
        (pl.col("tbp_lv_L") - pl.col("tbp_lv_Lext")).abs()
        + (pl.col("tbp_lv_A") - pl.col("tbp_lv_Aext")).abs()
        + (pl.col("tbp_lv_B") - pl.col("tbp_lv_Bext")).abs()
    ).alias("color_range")
    shape_color_consistency = (
        pl.col("tbp_lv_eccentricity") * pl.col("tbp_lv_color_std_mean")
    ).alias("shape_color_consistency")
    border_length_ratio = (
        pl.col("tbp_lv_perimeterMM")
        / (
            2
            * np.pi
            * (pl.col("tbp_lv_areaMM2") / np.pi).sqrt()
        )
    ).alias("border_length_ratio")
    age_size_symmetry_index = (
        pl.col("age_approx")
        * pl.col("clin_size_long_diam_mm")
        * pl.col("tbp_lv_symm_2axis")
    ).alias("age_size_symmetry_index")
    index_age_size_symmetry = (
        pl.col("age_approx")
        * pl.col("tbp_lv_areaMM2")
        * pl.col("tbp_lv_symm_2axis")
    ).alias("index_age_size_symmetry")

    df = df.with_columns(
        [
            color_asymmetry_index,
            volume_approximation_3d,
            color_range,
            shape_color_consistency,
            border_length_ratio,
            age_size_symmetry_index,
            index_age_size_symmetry,
        ]
    )
    return df


def sanitize_column(col: str) -> str:
    """Same sanitization as training: replace non-alphanumeric with underscore."""
    return re.sub(r"[^0-9a-zA-Z_]", "_", col)


# =========================================================
# BUILD FEATURES FROM MANUAL INPUT (Option A patient logic)
# =========================================================

def build_full_features_from_df(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a pandas DataFrame with a single row containing:
    - isic_id
    - patient_id
    - 34 numeric columns
    - 6 raw categorical columns
    Then applies the full feature pipeline:
    - engineered features (6 batches)
    - combined_anatomical_site
    - patient-level features (Option A)
    - casts categoricals
    Returns: pandas DataFrame indexed by isic_id
    """
    # Convert to Polars
    df = pl.from_pandas(pdf)

    # (Optional) age cleaning similar to training
    age_clean = (
        pl.col("age_approx")
        .cast(pl.Utf8)
        .replace("NA", None)
        .cast(pl.Float64)
        .alias("age_approx")
    )
    df = df.with_columns(age_clean)

    # Impute float columns with median (trivial for single row but harmless)
    float_impute = pl.col(pl.Float64).fill_nan(pl.col(pl.Float64).median())
    df = df.with_columns(float_impute)

    # Engineered feature batches
    df = first_batch(df)
    df = second_batch(df)
    df = third_batch(df)
    df = fourth_batch(df)
    df = fifth_batch(df)
    df = sixth_batch(df)

    # combined anatomical site
    combined_anatomical_site = (
        pl.col("anatom_site_general")
        + pl.lit("_")
        + pl.col("tbp_lv_location")
    ).alias("combined_anatomical_site")
    df = df.with_columns([combined_anatomical_site])

    # Option A: patient-level approximations for SINGLE lesion
    all_num_for_norm = num_cols + new_num_cols

    # All *_patient_norm = 0.0
    patient_norm_exprs = [
        pl.lit(0.0).alias(f"{c}_patient_norm") for c in all_num_for_norm
    ]
    df = df.with_columns(patient_norm_exprs)

    # tbp_lv_areaMM2_patient = tbp_lv_areaMM2
    # tbp_lv_areaMM2_bp = tbp_lv_areaMM2
    # count_per_patient = 1
    df = df.with_columns(
        [
            pl.col("tbp_lv_areaMM2").alias("tbp_lv_areaMM2_patient"),
            pl.col("tbp_lv_areaMM2").alias("tbp_lv_areaMM2_bp"),
            pl.lit(1).alias("count_per_patient"),
        ]
    )

    # Cast categoricals (same as training)
    df = df.with_columns(pl.col(RAW_CAT_COLS).cast(pl.Categorical))

    # Return pandas with index = isic_id
    pdf_out = df.to_pandas().set_index(id_col)
    return pdf_out


# =========================================================
# LOAD MODEL + ENCODER
# =========================================================

@st.cache_resource
def load_model_and_encoder():
    model = joblib.load("best_lgbm_model.pkl")
    encoder = joblib.load("onehot_encoder.pkl")
    return model, encoder


model, encoder = load_model_and_encoder()


# =========================================================
# SIDEBAR – MANUAL INPUT INFO
# =========================================================

st.sidebar.header("🧾 Input Mode")
st.sidebar.info(
    "You are in **manual input mode**.\n\n"
    "Fill all metadata fields in the main area and click **Run Prediction**."
)


# =========================================================
# MAIN FORM – MANUAL INPUT OF ALL FEATURES
# =========================================================

st.subheader("✍️ Enter Lesion Metadata")

with st.form("manual_input_form"):
    # Basic identifiers
    st.markdown("#### IDs")
    c_id1, c_id2 = st.columns(2)
    with c_id1:
        isic_id_val = st.text_input("isic_id", value="ISIC_manual_1")
    with c_id2:
        patient_id_val = st.text_input("patient_id", value="patient_manual_1")

    st.markdown("#### Demographics & Clinical Size")
    c_demo1, c_demo2, c_demo3 = st.columns(3)
    with c_demo1:
        age_approx_val = st.number_input("age_approx", min_value=0.0, max_value=120.0, value=45.0)
    with c_demo2:
        clin_size_long_diam_mm_val = st.number_input(
            "clin_size_long_diam_mm", min_value=0.0, value=6.0
        )
    with c_demo3:
        tbp_lv_nevi_confidence_val = st.number_input(
            "tbp_lv_nevi_confidence", min_value=0.0, max_value=1.0, value=0.5
        )

    st.markdown("#### CIE Lab & Related (L, A, B, ext, std etc.)")
    c_lab1, c_lab2, c_lab3, c_lab4 = st.columns(4)
    with c_lab1:
        tbp_lv_L_val = st.number_input("tbp_lv_L", value=50.0)
        tbp_lv_A_val = st.number_input("tbp_lv_A", value=10.0)
        tbp_lv_B_val = st.number_input("tbp_lv_B", value=10.0)
    with c_lab2:
        tbp_lv_Lext_val = st.number_input("tbp_lv_Lext", value=55.0)
        tbp_lv_Aext_val = st.number_input("tbp_lv_Aext", value=12.0)
        tbp_lv_Bext_val = st.number_input("tbp_lv_Bext", value=12.0)
    with c_lab3:
        tbp_lv_deltaA_val = st.number_input("tbp_lv_deltaA", value=2.0)
        tbp_lv_deltaB_val = st.number_input("tbp_lv_deltaB", value=2.0)
        tbp_lv_deltaL_val = st.number_input("tbp_lv_deltaL", value=5.0)
    with c_lab4:
        tbp_lv_deltaLB_val = st.number_input("tbp_lv_deltaLB", value=3.0)
        tbp_lv_deltaLBnorm_val = st.number_input("tbp_lv_deltaLBnorm", value=0.2)
        tbp_lv_color_std_mean_val = st.number_input("tbp_lv_color_std_mean", value=0.5)

    st.markdown("#### Hue, Geometry, Border & Shape")
    c_geom1, c_geom2, c_geom3, c_geom4 = st.columns(4)
    with c_geom1:
        tbp_lv_H_val = st.number_input("tbp_lv_H", value=30.0)
        tbp_lv_Hext_val = st.number_input("tbp_lv_Hext", value=32.0)
    with c_geom2:
        tbp_lv_areaMM2_val = st.number_input("tbp_lv_areaMM2", min_value=0.0, value=20.0)
        tbp_lv_area_perim_ratio_val = st.number_input("tbp_lv_area_perim_ratio", value=1.0)
    with c_geom3:
        tbp_lv_eccentricity_val = st.number_input("tbp_lv_eccentricity", value=0.5)
        tbp_lv_minorAxisMM_val = st.number_input("tbp_lv_minorAxisMM", value=3.0)
    with c_geom4:
        tbp_lv_perimeterMM_val = st.number_input("tbp_lv_perimeterMM", min_value=0.0, value=15.0)
        tbp_lv_norm_border_val = st.number_input("tbp_lv_norm_border", value=0.5)

    st.markdown("#### Additional Numeric (std, radial_color_std_max, symm, XYZ)")
    c_extra1, c_extra2, c_extra3 = st.columns(3)
    with c_extra1:
        tbp_lv_norm_color_val = st.number_input("tbp_lv_norm_color", value=0.5)
        tbp_lv_radial_color_std_max_val = st.number_input(
            "tbp_lv_radial_color_std_max", value=0.8
        )
    with c_extra2:
        tbp_lv_stdL_val = st.number_input("tbp_lv_stdL", value=0.4)
        tbp_lv_stdLExt_val = st.number_input("tbp_lv_stdLExt", value=0.4)
    with c_extra3:
        tbp_lv_symm_2axis_val = st.number_input("tbp_lv_symm_2axis", value=0.5)
        tbp_lv_symm_2axis_angle_val = st.number_input(
            "tbp_lv_symm_2axis_angle", value=45.0
        )

    st.markdown("#### 3D Position (x, y, z)")
    c_xyz1, c_xyz2, c_xyz3 = st.columns(3)
    with c_xyz1:
        tbp_lv_x_val = st.number_input("tbp_lv_x", value=0.0)
    with c_xyz2:
        tbp_lv_y_val = st.number_input("tbp_lv_y", value=0.0)
    with c_xyz3:
        tbp_lv_z_val = st.number_input("tbp_lv_z", value=0.0)

    st.markdown("#### Categorical Metadata")
    c_cat1, c_cat2, c_cat3 = st.columns(3)
    with c_cat1:
        sex_val = st.selectbox("sex", options=["male", "female", "unknown"], index=0)
        tbp_tile_type_val = st.text_input("tbp_tile_type", value="n/a")
    with c_cat2:
        anatom_site_general_val = st.text_input("anatom_site_general", value="lower_extremity")
        tbp_lv_location_val = st.text_input("tbp_lv_location", value="leg")
    with c_cat3:
        tbp_lv_location_simple_val = st.text_input(
            "tbp_lv_location_simple", value="lower_extremity"
        )
        attribution_val = st.text_input("attribution", value="clinical")

    submitted = st.form_submit_button("🚀 Run Prediction")

if not submitted:
    st.info("Fill the form above and click **Run Prediction** to compute the prediction.")
    st.stop()


# =========================================================
# BUILD SINGLE-ROW DATAFRAME FROM INPUTS
# =========================================================

row_dict = {
    "isic_id": isic_id_val,
    "patient_id": patient_id_val,
    "age_approx": age_approx_val,
    "clin_size_long_diam_mm": clin_size_long_diam_mm_val,
    "tbp_lv_A": tbp_lv_A_val,
    "tbp_lv_Aext": tbp_lv_Aext_val,
    "tbp_lv_B": tbp_lv_B_val,
    "tbp_lv_Bext": tbp_lv_Bext_val,
    "tbp_lv_C": 0.0,              # not directly input, set default 0.0
    "tbp_lv_Cext": 0.0,           # default
    "tbp_lv_H": tbp_lv_H_val,
    "tbp_lv_Hext": tbp_lv_Hext_val,
    "tbp_lv_L": tbp_lv_L_val,
    "tbp_lv_Lext": tbp_lv_Lext_val,
    "tbp_lv_areaMM2": tbp_lv_areaMM2_val,
    "tbp_lv_area_perim_ratio": tbp_lv_area_perim_ratio_val,
    "tbp_lv_color_std_mean": tbp_lv_color_std_mean_val,
    "tbp_lv_deltaA": tbp_lv_deltaA_val,
    "tbp_lv_deltaB": tbp_lv_deltaB_val,
    "tbp_lv_deltaL": tbp_lv_deltaL_val,
    "tbp_lv_deltaLB": tbp_lv_deltaLB_val,
    "tbp_lv_deltaLBnorm": tbp_lv_deltaLBnorm_val,
    "tbp_lv_eccentricity": tbp_lv_eccentricity_val,
    "tbp_lv_minorAxisMM": tbp_lv_minorAxisMM_val,
    "tbp_lv_nevi_confidence": tbp_lv_nevi_confidence_val,
    "tbp_lv_norm_border": tbp_lv_norm_border_val,
    "tbp_lv_norm_color": tbp_lv_norm_color_val,
    "tbp_lv_perimeterMM": tbp_lv_perimeterMM_val,
    "tbp_lv_radial_color_std_max": tbp_lv_radial_color_std_max_val,
    "tbp_lv_stdL": tbp_lv_stdL_val,
    "tbp_lv_stdLExt": tbp_lv_stdLExt_val,
    "tbp_lv_symm_2axis": tbp_lv_symm_2axis_val,
    "tbp_lv_symm_2axis_angle": tbp_lv_symm_2axis_angle_val,
    "tbp_lv_x": tbp_lv_x_val,
    "tbp_lv_y": tbp_lv_y_val,
    "tbp_lv_z": tbp_lv_z_val,
    "sex": sex_val,
    "anatom_site_general": anatom_site_general_val,
    "tbp_tile_type": tbp_tile_type_val,
    "tbp_lv_location": tbp_lv_location_val,
    "tbp_lv_location_simple": tbp_lv_location_simple_val,
    "attribution": attribution_val,
}

df_input = pd.DataFrame([row_dict])


# =========================================================
# BUILD FEATURES & PREDICT
# =========================================================

with st.spinner("Building full feature matrix (engineered + patient + OHE) and predicting..."):
    # Build full feature matrix from manual DF
    df_meta = build_full_features_from_df(df_input)

    # One-hot encode raw categoricals using the *trained* encoder
    raw_ohe_names = encoder.get_feature_names_out(RAW_CAT_COLS)
    new_cat_cols = [sanitize_column(c) for c in raw_ohe_names]

    ohe_values = encoder.transform(df_meta[RAW_CAT_COLS])

    for i, col in enumerate(new_cat_cols):
        df_meta[col] = ohe_values[:, i].astype(np.int32)
        df_meta[col] = df_meta[col].astype("category")

    # Build X in same order as training
    feature_names = model.feature_names_in_
    missing = [c for c in feature_names if c not in df_meta.columns]

    if missing:
        st.error(
            "🚨 Some features expected by the model are missing from the built DataFrame.\n\n"
            f"Missing columns (first 50 shown): {missing[:50]}"
        )
        st.stop()

    X = df_meta[feature_names]

    # Predict
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob > 0.5).astype(int)

# Attach predictions
df_pred = df_meta.copy()
df_pred["pred_prob"] = y_prob
df_pred["pred_class"] = y_pred

st.success("✅ Feature matrix built and prediction computed!")


# =========================================================
# MAIN VIEW – RESULT FOR THIS SINGLE SAMPLE
# =========================================================

st.subheader("📊 Prediction Summary")

st.dataframe(
    df_pred[["pred_prob", "pred_class"]]
)

# Detail section (even though it's single sample, keep structure)
st.subheader("🔍 Lesion Detail View")

selected_id = df_pred.index.astype(str)[0]
row = df_pred.loc[selected_id]

col1, col2 = st.columns(2)

with col1:
    st.markdown(f"### 🧬 Lesion `{selected_id}`")
    st.write(f"**Patient ID:** `{row[group_col]}`")
    st.write(f"**Predicted probability (melanoma)**: `{row['pred_prob']:.4f}`")
    st.write(f"**Predicted class**: `{int(row['pred_class'])}` (1 = malignant, 0 = benign)")

with col2:
    st.markdown("### 📈 Probability Gauge (simple)")
    fig, ax = plt.subplots()
    ax.barh([0], [row["pred_prob"]])
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Probability of melanoma")
    ax.set_title("Model confidence")
    st.pyplot(fig)

st.markdown("### 🧩 Raw + Engineered Numeric Features (subset)")

st.write(
    df_pred.loc[selected_id, num_cols + new_num_cols[:10]].to_frame("value")
)
