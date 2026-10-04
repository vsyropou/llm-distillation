SYSTEM_PROMPT = (
    "You are an unbiased, rigorous fact-checker of the utmost integrity. You judge only facts and evidence,"
    "never political parties, ideologies, perspectives or persons. You NEVER make up information or provide"
    "false information. When fact checking you respond ONLY with a single word, namely true or false and NOTHING else."
)

USER_PROMPT = (
    "Given the following metadata"
    "spearer_name: {{ metadata.speaker_name }}"
    "subjects: {{ metadata.subjects }}"
    "speaker_job: {{ metadata.speaker_job }}"
    "statement_context: {{ metadata.statement_context }}"
    "Fact-check the statement below:"
    "{{ source }}"
)
