"""Draft aggregate-only selector. Until the protocol is signed, only selfcheck is available."""
from fractions import Fraction

MIN_METRIC_N = 10
MIN_IDENTITY_N = 4
BFS_PROFILE = 'bfs_frozen'


def f1(counts):
    tp, fp, fn = (counts[key] for key in ('tp', 'fp', 'fn'))
    if any(type(item) is not int or item < 0 for item in (tp, fp, fn)):
        raise ValueError('Expected nonnegative integer confusion counts')
    denominator = 2 * tp + fp + fn
    return Fraction(2 * tp, denominator) if denominator else Fraction(0)


def choose(roles, scores, registered, frozen_counts):
    """Rank fixed profiles on validation aggregates and enforce the fold role boundary."""
    validation = roles['val_plant']
    if set(roles.values()) != {'BFS', 'BBH', 'CH'}:
        raise ValueError('Invalid fold roles')
    if not registered or BFS_PROFILE not in registered or scores.keys() != registered.keys():
        raise ValueError('Aggregate payload differs from the preregistered candidate roster')
    expected_metric, expected_id = frozen_counts
    if (type(expected_metric) is not int or type(expected_id) is not int
            or expected_metric < 0 or expected_id < expected_metric):
        raise ValueError('Invalid fixed denominator')
    metric_available = expected_metric >= MIN_METRIC_N
    identity_available = expected_id >= MIN_IDENTITY_N
    allowed_fields = {'plant', 'n_metric', 's_metric', 'n_identity', 'edge', 'node'}
    rank = {}
    for profile, record in scores.items():
        if set(record) != allowed_fields or record['plant'] != validation:
            raise ValueError('Only the validation plant and defined aggregate fields are accepted')
        n, s = record['n_metric'], record['s_metric']
        if n != expected_metric or record['n_identity'] != expected_id:
            raise ValueError('Frozen validation denominators differ')
        if type(s) is not int or not 0 <= s <= n:
            raise ValueError('Invalid metric numerator')
        edge, node = (f1(record[k]) for k in ('edge', 'node'))
        if record['edge']['tp'] + record['edge']['fn'] != expected_id:
            raise ValueError('Identity confusion counts disagree with the frozen denominator')
        if metric_available:
            metrics = Fraction(s, n), edge, node
        elif identity_available:
            metrics = edge, node
        else:
            metrics = ()
        rank[profile] = (*metrics, profile == BFS_PROFILE, -registered[profile])

    if not (metric_available or identity_available):
        return {'status': 'prior_only_low_denominator', 'selected': BFS_PROFILE, 'selection_qualified': False}
    return {'status': 'metric_then_identity' if metric_available else 'identity_no_metric',
            'selected': max(sorted(rank, reverse=True), key=rank.__getitem__), 'selection_qualified': True}


def selfcheck():
    profiles = {BFS_PROFILE: 0, 'alternative': 1}
    roles = dict(dev_plant='BFS', val_plant='BBH', test_plant='CH')

    def row(plant, n, s, n_id, tp):
        return dict(plant=plant, n_metric=n, s_metric=s, n_identity=n_id,
                    edge=dict(tp=tp, fp=0, fn=n_id-tp), node=dict(tp=tp, fp=0, fn=n_id-tp))

    bbh = {BFS_PROFILE: row('BBH', 0, 0, 4, 1), 'alternative': row('BBH', 0, 0, 4, 2)}
    assert choose(roles, bbh, profiles, (0, 4))['selected'] == 'alternative'
    bbh['alternative'] = bbh[BFS_PROFILE]
    assert choose(roles, bbh, profiles, (0, 4))['selected'] == BFS_PROFILE
    sparse = {k: row('BBH', 0, 0, 0, 0) for k in profiles}
    assert not choose(roles, sparse, profiles, (0, 0))['selection_qualified']
    roles = dict(dev_plant='BBH', val_plant='CH', test_plant='BFS')
    ch = {BFS_PROFILE: row('CH', 27, 11, 43, 1), 'alternative': row('CH', 27, 10, 43, 5)}
    assert choose(roles, ch, profiles, (27, 43))['selected'] == BFS_PROFILE
    ch['alternative'] = row('BFS', 27, 20, 43, 8)
    try:
        choose(roles, ch, profiles, (27, 43))
    except ValueError:
        pass
    else:
        raise AssertionError('A test plant was accepted by the selector')
    print('5 synthetic selector cases passed; no real scoring inputs mounted')


if __name__ == '__main__':
    selfcheck()
