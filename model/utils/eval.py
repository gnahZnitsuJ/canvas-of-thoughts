"""Score next-token predictions and expose prefix snapshots for demonstrations."""

import numpy as np

from utils.forecast import forecast_pairs


def iter_prediction_steps(runtime, tokens, top_k):
    """Reset once per usable sequence and advance once per adjacent token pair.

    Yield the input, target and ranked predictions. With top_k=None the third
    value is the current vector, so calibration can skip vocabulary ranking.
    """
    if len(tokens) < 2:
        return

    runtime.reset_context()
    for token, target in forecast_pairs(tokens):
        yield token, target, runtime.advance_recall(token, top_k=top_k)


def iter_next_token_predictions(runtime, tokens, top_k=3):
    """Yield predictions with independent prefix snapshots for display."""
    # Copying every prefix costs quadratic work over a long sequence. Only
    # callers that display the history need to pay for these snapshots.
    prefix = []
    for token, target, predictions in iter_prediction_steps(runtime, tokens, top_k):
        prefix.append(token)
        yield {
            "prefix": tuple(prefix),
            "target": target,
            "predictions": predictions,
        }


def evaluate_model_prefix_replay(runtime, test_sequences, max_examples=50, top_k=3):
    """Replay each prefix from reset for legacy top-1 accuracy comparisons."""
    correct = 0
    total = 0

    print("\nEvaluating model with prefix replay...")
    if max_examples <= 0:
        print("\nTest Accuracy (top-1, 0 samples): 0.000")
        return 0.0

    for tokens in test_sequences:
        if len(tokens) < 2:
            continue

        for index in range(len(tokens) - 1):
            prefix = tokens[: index + 1]
            target = tokens[index + 1]

            preds = runtime.predict_next_sequence(prefix, top_k=top_k)

            if not preds:
                continue

            predicted_word = preds[0][0]

            if predicted_word == target:
                correct += 1

            total += 1

            if total >= max_examples:
                break

        if total >= max_examples:
            break

    accuracy = correct / total if total > 0 else 0.0

    print(f"\nTest Accuracy (top-1, {total} samples): {accuracy:.3f}")
    return accuracy


def evaluate_model_streaming_metrics(
    runtime,
    test_sequences,
    max_examples=50,
    top_k=3,
):
    """Score up to max_examples nonempty rankings across all sequences."""
    topk_key = f"top{top_k}_accuracy"
    if max_examples <= 0:
        return {
            "total": 0,
            "top1_accuracy": 0.0,
            topk_key: 0.0,
            "mean_target_similarity": 0.0,
            "mean_top_score": 0.0,
        }

    correct_top1 = 0
    correct_topk = 0
    total = 0
    target_similarity_sum = 0.0
    top_score_sum = 0.0

    for tokens in test_sequences:
        for _, target, predictions in iter_prediction_steps(runtime, tokens, top_k):
            if not predictions:
                continue

            predicted_words = [word for word, _ in predictions]

            if predicted_words[0] == target:
                correct_top1 += 1

            if target in predicted_words:
                correct_topk += 1

            top_score_sum += predictions[0][1]

            pred_vec = runtime.current_prediction_vector()
            target_vec = runtime._vector_for(target)
            denominator = max(
                np.linalg.norm(pred_vec) * np.linalg.norm(target_vec),
                1e-12,
            )
            target_similarity_sum += float((pred_vec @ target_vec) / denominator)

            total += 1
            if total >= max_examples:
                break

        if total >= max_examples:
            break

    return {
        "total": total,
        "top1_accuracy": correct_top1 / total if total else 0.0,
        topk_key: correct_topk / total if total else 0.0,
        "mean_target_similarity": target_similarity_sum / total if total else 0.0,
        "mean_top_score": top_score_sum / total if total else 0.0,
    }


def evaluate_model_streaming(runtime, test_sequences, max_examples=50, top_k=3):
    """Evaluate the streaming path and return the collected metrics."""
    metrics = evaluate_model_streaming_metrics(
        runtime,
        test_sequences,
        max_examples=max_examples,
        top_k=top_k,
    )

    print("\nEvaluating model with streaming state...")
    print(
        f"\nTest Accuracy (top-1, {metrics['total']} samples): "
        f"{metrics['top1_accuracy']:.3f}"
    )
    return metrics


def evaluate_model(runtime, test_sequences, max_examples=50, top_k=3):
    """Default evaluator used by the main workflow.

    Streaming evaluation is now the default because the root context module is
    the canonical state path.
    """
    return evaluate_model_streaming(
        runtime,
        test_sequences,
        max_examples=max_examples,
        top_k=top_k,
    )
