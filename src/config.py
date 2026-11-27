from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "SendGuard900K.csv"

TIME_COL = "campaign_sent_time"
TARGET_24H_COL = "campaign_unique_clicks_count_1440"
TARGET_30M_COL = "campaign_unique_clicks_count_30"
TARGET_COL = "target"

RANDOM_STATE = 42

# Предварительный список признаков для baseline.
# Финальный список согласуем после проверки доступности и утечек.
BASE_FEATURES = [
    "client_id",
    "client_tag_name",
    "client_tag_num",
    "campaign_test_part",
    "campaign_test_type",
    "campaign_sent_time",
    "message_content_size",
    "message_images_count",
    "message_embedded_images_count",
    "message_embedded_images_size",
    "message_embedded_files_count",
    "message_embedded_files_size",
    "message_links_count",
    "message_links_blocked_count",
    "message_personalization_tags_count",
    "message_personalization_tags_in_sender_email_count",
    "message_personalization_tags_in_subject_count",
    "message_personalization_tags_in_html_body_count",
    "message_personalization_tags_in_text_body_count",
    "custom_fields_used_in_campaign",
    "campaign_subscribers_count",
    "campaign_opens_count_30",
    "campaign_unique_opens_count_30",
    "campaign_clicks_count_30",
    "campaign_unique_clicks_count_30",
    "campaign_soft_bounced_count_30",
    "campaign_hard_bounced_count_30",
    "campaign_resigned_count_30",
    "campaign_complaint_count_30",
    "domain_in_links_min_creation_time",
    "domain_in_links_max_creation_time",
    "domain_in_links_avg_creation_time",
    "domain_in_links_most_used_creation_time",
    "domain_in_links_min_creation_time_diff",
    "domain_in_links_max_creation_time_diff",
    "domain_in_links_avg_creation_time_diff",
    "domain_in_links_most_used_creation_time_diff",
    "registrar_domain_number",
    "domain_number",
]
