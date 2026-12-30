import torch


def macro_f1(y_true, y_pred):
    scores = []
    for class_id in sorted(set(y_true) | set(y_pred)):
        tp = sum(y == class_id and p == class_id for y, p in zip(y_true, y_pred))
        fp = sum(y != class_id and p == class_id for y, p in zip(y_true, y_pred))
        fn = sum(y == class_id and p != class_id for y, p in zip(y_true, y_pred))
        denominator = 2 * tp + fp + fn
        scores.append((2 * tp / denominator) if denominator else 0.0)
    return sum(scores) / len(scores)


def bin_confusion(y_true, y_pred):
    return {
        "tn": sum(y == 0 and p == 0 for y, p in zip(y_true, y_pred)),
        "fp": sum(y == 0 and p == 1 for y, p in zip(y_true, y_pred)),
        "fn": sum(y == 1 and p == 0 for y, p in zip(y_true, y_pred)),
        "tp": sum(y == 1 and p == 1 for y, p in zip(y_true, y_pred)),
    }


def factorized_state_probability(location_probability, severity_probability):
    batch = location_probability.shape[0]
    state_probability = torch.zeros(
        batch, 10, device=location_probability.device
    )
    for location in range(4):
        for severity in range(4):
            if location == 0 or severity == 0:
                state = 0
            else:
                state = {1: 1, 2: 4, 3: 7}[location] + severity - 1
            state_probability[:, state] += (
                location_probability[:, location] * severity_probability[:, severity]
            )
    return state_probability
