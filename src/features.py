import pandas as pd

from src.config import TARGET_30M_COL

AUDIENCE_COLUMN = "campaign_subscribers_count"
EARLY_OPENS_COLUMN = "campaign_unique_opens_count_30"

# Keep the column order used to fit the selected LightGBM model.
BASELINE_INPUT_COLUMNS = (
    "message_content_size",
    "message_images_count",
    "message_embedded_images_count",
    "message_embedded_images_size",
    "message_embedded_files_count",
    "message_embedded_files_size",
    "message_links_count",
    "message_personalization_tags_count",
    "message_personalization_tags_in_sender_email_count",
    "message_personalization_tags_in_subject_count",
    "message_personalization_tags_in_html_body_count",
    "message_personalization_tags_in_text_body_count",
    AUDIENCE_COLUMN,
    "custom_fields_used_in_campaign",
    "campaign_opens_count_30",
    EARLY_OPENS_COLUMN,
    "campaign_clicks_count_30",
    TARGET_30M_COL,
    "campaign_soft_bounced_count_30",
    "campaign_hard_bounced_count_30",
    "campaign_resigned_count_30",
    "campaign_complaint_count_30",
)


def build_baseline_features(data):
    """Build the 26 features available at prediction time."""
    features = data.loc[:, list(BASELINE_INPUT_COLUMNS)].copy()
    for column in features.select_dtypes(exclude="number"):
        features[column] = pd.to_numeric(features[column], errors="coerce")

    audience = features[AUDIENCE_COLUMN].where(features[AUDIENCE_COLUMN].gt(0))
    clicks = features[TARGET_30M_COL]
    opens = features[EARLY_OPENS_COLUMN]
    features["ctr_30"] = 100 * clicks.where(clicks.between(0, audience)) / audience
    features["open_rate_30"] = 100 * opens.where(opens.between(0, audience)) / audience
    features["ctor_30"] = 100 * clicks / opens.where(opens.gt(0))
    features["zero_opens_30"] = opens.eq(0).astype(float).where(opens.notna())
    return features
