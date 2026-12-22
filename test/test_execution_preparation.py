import json
import math

from marvin_policy_server.execution_preparation import PolicyPreparation
import pytest


def payload():
    return json.dumps({
        'joint_names': list(range(12)),
        'position_unit': 'rad',
        'model': 'marvin',
        'sampled_at': 10.0,
        'joint_age': 0.0,
        'imu_age': 0.0,
        'positions': [0.0] * 12,
        'last_targets': [0.2] * 12,
    })


def test_prepare_cannot_start_active_policy_and_first_command_preserves_entry_target():
    now = [10.0]
    p = PolicyPreparation(range(12), clock=lambda: now[0])
    with pytest.raises(ValueError):
        p.prepare('epoch', payload(), released=False)
    p.prepare('epoch', payload(), released=True)
    assert p.command([1.0] * 12) is None
    p.start()
    assert p.command([1.0] * 12) == (0.2,) * 12
    now[0] = 12.0
    assert p.command([1.0] * 12) == (1.0,) * 12
    assert p.sequence == 2


def test_expired_prepare_cannot_activate_and_bad_state_is_rejected():
    now = [10.0]
    p = PolicyPreparation(range(12), clock=lambda: now[0])
    p.prepare('epoch', payload(), released=True)
    now[0] = 16.0
    with pytest.raises(ValueError):
        p.start()
    with pytest.raises(ValueError):
        p.prepare('new', payload(), released=True)


@pytest.mark.parametrize('sign', [-1, 1])
def test_completed_blend_preserves_exact_joint_limits_and_subsequent_targets(sign):
    now = [10.0]
    p = PolicyPreparation(range(12), clock=lambda: now[0])
    state = json.loads(payload())
    state['last_targets'] = [-0.65 * sign] * 12
    p.prepare('epoch', json.dumps(state), released=True)
    p.start()
    targets = [1.623156204 * sign] * 12
    now[0] = 11.999999999
    assert all(v * sign < 1.623156204 for v in p.command(targets))
    now[0] = 12.0
    assert p.command(targets) == tuple(targets)
    now[0] = 104.0
    assert p.command(targets) == tuple(targets)
    targets[11] = math.nextafter(targets[11], 2.0 * sign)
    assert p.command(targets) == tuple(targets)
    assert p.sequence == 4
