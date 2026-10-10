"""Conservative empirical gates; conditional speed cannot hide lost escapes."""
import statistics


def qualifyTimeRows(rows: list[dict], primary: str = 'junction') -> dict:
    baselines = {(row['opponent'], row['episodeId']): row for row in rows if row['policy'] == primary}
    learned = {(row['opponent'], row['episodeId']): row for row in rows if row['policy'] == 'learned'}
    if not baselines or set(baselines) != set(learned):
        raise ValueError('Qualification requires exactly matching baseline and learned cases')
    pairedTimes = []
    opponentResults = {}
    for opponent in sorted({key[0] for key in baselines}):
        keys = [key for key in baselines if key[0] == opponent]
        oldEscapes = sum(baselines[key]['outcome'] == 'escaped' for key in keys)
        newEscapes = sum(learned[key]['outcome'] == 'escaped' for key in keys)
        times = [learned[key]['elapsedSeconds'] - baselines[key]['elapsedSeconds'] for key in keys
                 if learned[key]['outcome'] == baselines[key]['outcome'] == 'escaped']
        pairedTimes.extend(times)
        opponentResults[opponent] = {'cases': len(keys), 'baselineEscapes': oldEscapes,
                                    'learnedEscapes': newEscapes, 'escapeRateMaintained': newEscapes >= oldEscapes,
                                    'bothEscaped': len(times),
                                    'pairedMeanLearnedMinusBaselineSeconds': statistics.mean(times) if times else None}
    speed = statistics.mean(pairedTimes) if pairedTimes else None
    noRateRegression = all(row['escapeRateMaintained'] for row in opponentResults.values())
    return {'primaryBaseline': primary, 'opponents': opponentResults,
            'allOpponentEscapeRatesMaintained': noRateRegression,
            'pairedSuccessfulCases': len(pairedTimes), 'pairedMeanLearnedMinusBaselineSeconds': speed,
            'empiricalImprovement': noRateRegression and speed is not None and speed < 0,
            'limitations': 'Empirical known-layout gate; conditional times exclude failures, which are reported separately. Not proof of optimality or robustness.'}
