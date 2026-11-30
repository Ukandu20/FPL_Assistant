from fpl_assistant.providers.whoscored.clean.whoscored_cleaner import _infer_carries
import pandas as pd


def test_carry_links_events_and_stops_at_period_boundary():
    events = pd.DataFrame([
        dict(provider_match_id='m', provider_team_id='t', provider_player_id='p', event_id='a', period='FirstHalf', type='Pass', is_successful=True, x=10, y=50, end_x=20, end_y=50, is_touch=True, is_set_piece=False, expanded_minute=45, second=0),
        dict(provider_match_id='m', provider_team_id='t', provider_player_id='p', event_id='b', period='FirstHalf', type='Pass', is_successful=True, x=30, y=50, end_x=40, end_y=50, is_touch=True, is_set_piece=False, expanded_minute=45, second=5),
        dict(provider_match_id='m', provider_team_id='t', provider_player_id='p', event_id='c', period='SecondHalf', type='Pass', is_successful=True, x=50, y=50, end_x=60, end_y=50, is_touch=True, is_set_piece=False, expanded_minute=45, second=9),
    ])
    flags, carries = _infer_carries(events)
    assert flags['_carry'].tolist() == [False, True, False]
    assert carries[['start_event_id', 'end_event_id']].values.tolist() == [['a', 'b']]
    assert carries.iloc[0]['distance_m'] == 10.5
    assert bool(carries.iloc[0]['is_progressive'])


def test_pass_coordinates_and_missing_endpoint():
    from fpl_assistant.providers.whoscored.clean.whoscored_cleaner import _normalize_events
    events = pd.DataFrame([
        dict(game_id=1, id=1, event_id=1, team_id=2, player_id=3, type='Pass', period='FirstHalf', outcome_type='Successful', x=70, y=50, end_x=90, end_y=50, qualifiers="[{'type': {'displayName': 'Cross'}}]"),
        dict(game_id=1, id=2, event_id=2, team_id=2, player_id=3, type='Pass', period='FirstHalf', outcome_type='Successful', x=10, y=50, end_x=None, end_y=None, qualifiers='[]'),
    ])
    context = pd.DataFrame([dict(provider_match_id='1', game_date='2025-01-01', kickoff_utc='', gameweek=1, home_team_id='t', away_team_id='u')])
    result = _normalize_events(events, match_map={'1': 'm'}, team_map={'2': 't'}, player_map={'3': 'p'}, player_names={'p': 'P'}, team_names={'t': 'T', 'u': 'U'}, context=context, season='2025-2026', provider_season='2025')
    assert result.loc[0, 'pass_distance_m'] == 21
    assert result.loc[0, 'pass_angle_degrees'] == 0
    assert result.loc[0, 'pass_direction'] == 'forward'
    assert bool(result.loc[0, 'is_cross']) and bool(result.loc[0, 'is_progressive_pass'])
    assert bool(result.loc[0, 'is_box_entry_pass'])
    assert not bool(result.loc[1, 'has_end_coordinates'])
    assert pd.isna(result.loc[1, 'pass_distance_m'])
