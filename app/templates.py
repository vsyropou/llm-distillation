SYSTEM_PROMPT = "Classify the factual accuracy of the statement. Respond with exactly one label: true or false."

USER_PROMPT = (
    "Given the following metadata"
    "speaker: {{ metadata.speaker_name }}"
    "subjects: {{ metadata.subjects }}"
    "speaker job: {{ metadata.speaker_job }}"
    "context: {{ metadata.statement_context }}"
    "statement: {{ source }}"
)

EXPLAIN_PROMPT = (
    "Statement: {{ source }}"
    "Metadata:"
    "speaker: {{ metadata.speaker_name }}"
    "subjects: {{ metadata.subjects }}"
    "speaker job: {{ metadata.speaker_job }}"
    "context: {{ metadata.statement_context }}"
    "Classifier prediction: {{ is_true }}"
    "Explain concisely why the classifier's prediction may be supported by the"
    "information available in the statement and metadata. Do not invent evidence."
)
