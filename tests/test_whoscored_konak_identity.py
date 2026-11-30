import pandas as pd
from fpl_assistant.providers.whoscored.clean.whoscored_cleaner import _player_resolution

IDENTITY_COLUMNS = ["entity_type", "provider", "provider_id", "provider_name", "canonical_id", "valid_from", "valid_to", "match_method", "match_confidence", "review_status"]


def test_konak_and_igor_thiago_keep_distinct_existing_ids():
    players = pd.DataFrame([
        {'provider_player_id': '495584', 'provider_player_name': 'Yunus Konak', 'provider_team_id': '13'},
        {'provider_player_id': '443784', 'provider_player_name': 'Igor Thiago', 'provider_team_id': '13'},
    ])
    existing = pd.DataFrame([
        dict(entity_type='player', provider='whoscored', provider_id='495584', provider_name='Yunus Konak', canonical_id='cf044c5a', valid_from='', valid_to='', match_method='reviewed_override', match_confidence=1.0, review_status='approved'),
        dict(entity_type='player', provider='whoscored', provider_id='443784', provider_name='Igor Thiago', canonical_id='11c3c63c', valid_from='', valid_to='', match_method='reviewed_override', match_confidence=1.0, review_status='approved'),
    ], columns=IDENTITY_COLUMNS)
    audit, _ = _player_resolution(players, player_lookup={'yunus konak': 'cf044c5a', 'igor thiago': '11c3c63c'}, master_players={}, player_aliases={}, team_map={'13': 'bre'}, season='2024-2025', existing=existing)
    assert dict(zip(audit['provider_id'], audit['canonical_id'])) == {'443784': '11c3c63c', '495584': 'cf044c5a'}
    rebuilt, _ = _player_resolution(players, player_lookup={'yunus konak': 'cf044c5a', 'igor thiago': '11c3c63c'}, master_players={}, player_aliases={}, team_map={'13': 'bre'}, season='2024-2025', existing=pd.DataFrame(columns=IDENTITY_COLUMNS))
    assert dict(zip(rebuilt['provider_id'], rebuilt['canonical_id'])) == {'443784': '11c3c63c', '495584': 'cf044c5a'}
