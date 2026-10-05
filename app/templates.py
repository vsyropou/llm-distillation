SYSTEM_PROMPT = "Classify the factual accuracy of the statement. Respond with exactly one label: true or false."

USER_PROMPT = (
    "Given the following metadata"
    "speaker: {{ metadata.speaker_name }}"
    "subjects: {{ metadata.subjects }}"
    "speaker job: {{ metadata.speaker_job }}"
    "context: {{ metadata.statement_context }}"
    "statement: {{ source }}"
)
