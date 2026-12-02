import numpy as np
import pytest

from jetassign.assign import assignment_table, truth_index
from jetassign.data import Labelled
from jetassign.slots import slot_statistics


def test_slot_statistics_on_three_hand_made_events():
    table = assignment_table(5)
    jets = np.zeros((3, 5, 5), dtype=np.float32)
    jets[0, :, 4] = [1, 1, 0, 1, 1]
    jets[1, :, 4] = [1, 0, 1, 1, 0]
    jets[2, :, 4] = [0, 1, 0, 0, 0]
    n_jets = np.array([5, 4, 5])
    truth = truth_index(table, np.array([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 9]]))
    assert truth.tolist()[2] == -1
    found = slot_statistics(Labelled(jets, n_jets, truth), table)
    assert found["events"] == 3 and found["events_inside"] == 2
    # slot 4 is real in events 0 and 2 only
    assert found["btag_rate"] == pytest.approx([2 / 3, 2 / 3, 1 / 3, 2 / 3, 1 / 2])
    assert found["true_share"] == [1.0, 1.0, 1.0, 1.0, 0.0]
    # the true jets carry 3 + 3 tags in 8 slots, the only other real jet has one
    assert found["btag_of_true_jets"] == pytest.approx(6 / 8)
    assert found["btag_of_other_jets"] == 1.0
