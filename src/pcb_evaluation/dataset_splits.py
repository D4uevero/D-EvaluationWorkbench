"""Split names and proportional sample counts shared by dataset workflows."""

DATASET_SPLITS = ("train", "val", "test")
DEFAULT_SPLIT_RATIOS = (80, 10, 10)


def split_counts(total, ratios):
    if (len(ratios) != len(DATASET_SPLITS) or any(not isinstance(ratio, int) or ratio < 0 for ratio in ratios)
            or not any(ratios)):
        raise ValueError("请输入训练集、验证集和测试集的比例，至少一项大于 0。")
    weight = sum(ratios)
    shares = [divmod(total * ratio, weight) for ratio in ratios]
    counts = [count for count, _ in shares]
    # Round down first, then give remaining samples to the largest fractional shares.
    priority = sorted(range(len(shares)), key=lambda index: -shares[index][1])
    for index in priority[:total - sum(counts)]:
        counts[index] += 1
    return tuple(counts)
