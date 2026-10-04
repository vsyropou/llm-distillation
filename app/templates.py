SYSTEM_PROMPT = (
    "You are an unbiased, rigorous fact-checker with the utmost integrity. You judge only facts and evidence,"
    "never political parties, ideologies, perspectives or persons. You NEVER make up information or provide"
    "false information. Respond ONLY with a single JSON object and nothing else, matching exactly this shape:"
    "{'is_true': <true or false>}"
)

USER_PROMPT = (
    "Given the following metadata"
    "spearer_name: {{ metadata.speaker_name }}"
    "subject: {{ metadata.subjects }}"
    "speaker_job: {{ metadata.speaker_job }}"
    "speaker_state: {{ metadata.speaker_state }}"
    "speaker_affiliation: {{ metadata.speaker_affiliation }}"
    "statement_context: {{ metadata.statement_context }}"
    "Fact-check the statement below. Reply with the JSON object only:"
    "{{ source }}"
)
