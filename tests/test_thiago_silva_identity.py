from pathlib import Path
import pandas as pd
from fpl_assistant.providers.fpl.pipelines.clean_and_enrich import load_fpl_code_registry, resolve_player_id


def test_thiago_silva_fpl_code_and_2020_name_resolve_separately(tmp_path: Path):
    registry = tmp_path / 'registry'
    (registry / 'bridges').mkdir(parents=True)
    pd.DataFrame([
        {'provider': 'fpl', 'provider_id': '51090', 'canonical_id': '92dff10a', 'match_method': 'reviewed_override'},
        {'provider': 'fpl', 'provider_id': '502500', 'canonical_id': '11c3c63c', 'match_method': 'reviewed_override'},
    ]).to_csv(registry / 'bridges' / 'player_ids.csv', index=False)
    codes, _ = load_fpl_code_registry(registry, tmp_path / 'processed', target_season='2020-2021')
    assert codes['51090'] == '92dff10a'
    assert codes['502500'] == '11c3c63c'
    assert resolve_player_id('Thiago Thiago', {}, {'thiago thiago': '92dff10a'}, 85) == '92dff10a'
