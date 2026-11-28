"""Public vocabulary and validation for the six Galaxus image labels."""

CLASSES = {
    "subject": ("full_product", "detail_closeup", "accessories", "packaging",
                "package_and_product", "multipack_trade_unit", "delivery_scope",
                "product_grouping", "multiview", "energy_label", "infographic", "logo", "placeholder"),
    "background": ("white", "color", "scene_lifestyle"),
    "perspective": ("front_head_on", "front_angle_left", "front_angle_right",
                    "back_head_on", "back_angle_left", "back_angle_right",
                    "left_side", "right_side", "top_down", "bottom_up"),
    "individuals": ("individual_present", "none"),
    "text_classification": ("certification_seal", "technical_specs", "promotional_text",
                            "nutritional_info", "other", "none"),
    "text_language": ("German", "English", "French", "Italian", "Dutch", "other", "none"),
}

CATALOG_FIELDS = ("product_title", "product_type", "brand", "category", "subcategory")


def validate_labels(value):
    if not isinstance(value, dict) or value.keys() != CLASSES.keys():
        raise ValueError("expected exactly the six catalogue dimensions")
    if any(value[field] not in choices for field, choices in CLASSES.items()):
        raise ValueError("a model label is outside the catalogue vocabulary")
    return {field: value[field] for field in CLASSES}


def scored_label(row, field):
    source = row[field + "_source"]
    relevant = row[field + "_relevant"]
    if source not in {"human", "model"} or relevant not in {"true", "false", True, False}:
        raise ValueError("unrecognized label provenance or relevance flag")
    if source == "human" and relevant in {"true", True}:
        if row[field] not in CLASSES[field]:
            raise ValueError(f"invalid reference class for {field}")
        return row[field]
    return None
