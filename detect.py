#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import cv2


PROJECT_DIR = Path(__file__).resolve().parent
TRAINING_SET = ("20", "50", "100", "500")


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Could not read image: {}".format(path))
    return image


def detect_denomination(test_image, ratio=0.789, min_matches=8):
    orb = cv2.ORB_create()
    _, test_descriptors = orb.detectAndCompute(test_image, None)
    if test_descriptors is None:
        return None, []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    scores = []
    best = None

    for denomination in TRAINING_SET:
        training_path = PROJECT_DIR / "files" / "{}.jpg".format(denomination)
        training_image = load_image(training_path)
        _, training_descriptors = orb.detectAndCompute(training_image, None)
        if training_descriptors is None:
            scores.append((denomination, 0))
            continue

        matches = bf.knnMatch(test_descriptors, training_descriptors, k=2)
        good = [
            pair
            for pair in matches
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
        ]
        score = len(good)
        scores.append((denomination, score))

        if score > min_matches and (best is None or score > best[1]):
            best = (denomination, score, training_image)

    if best is None:
        return None, scores

    return best, scores


def build_parser():
    parser = argparse.ArgumentParser(
        description="Detect an Indian currency denomination in an image."
    )
    parser.add_argument("image", type=Path, help="Path to the test image")
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.789,
        help="Lowe ratio threshold for matching features (default: 0.789)",
    )
    parser.add_argument(
        "--min-matches",
        type=int,
        default=8,
        help="Minimum good matches required (default: 8)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the keypoint match visualization",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the detection result as JSON",
    )
    return parser


def show_matches(test_image, best_match, ratio):
    denomination, _, training_image = best_match
    orb = cv2.ORB_create()
    test_keypoints, test_descriptors = orb.detectAndCompute(test_image, None)
    training_keypoints, training_descriptors = orb.detectAndCompute(training_image, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(test_descriptors, training_descriptors, k=2)
    good = [
        [pair[0]]
        for pair in matches
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    ]
    visualization = cv2.drawMatchesKnn(
        test_image,
        test_keypoints,
        training_image,
        training_keypoints,
        good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imshow("Currency matches: Rs. {}".format(denomination), visualization)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    args = build_parser().parse_args()

    if args.ratio <= 0 or args.ratio >= 1:
        print("Error: --ratio must be between 0 and 1.", file=sys.stderr)
        return 2
    if args.min_matches < 0:
        print("Error: --min-matches cannot be negative.", file=sys.stderr)
        return 2

    try:
        test_image = load_image(args.image)
    except ValueError as error:
        print("Error: {}".format(error), file=sys.stderr)
        return 2

    best, scores = detect_denomination(
        test_image,
        ratio=args.ratio,
        min_matches=args.min_matches,
    )

    if args.json:
        result = {
            "detected": best[0] if best else None,
            "matches": scores,
        }
        print(json.dumps(result))
    elif best:
        print("Detected denomination: Rs. {}".format(best[0]))
        print("Good matches: {}".format(best[1]))
    else:
        print("No match found")
        print("Scores: {}".format(scores))

    if args.show and best:
        show_matches(test_image, best, args.ratio)

    return 0 if best else 1


if __name__ == "__main__":
    sys.exit(main())
