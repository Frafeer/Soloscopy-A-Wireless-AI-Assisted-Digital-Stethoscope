// Reference Dart implementation of the AdaBoost-abstain model (model.json).
//
// WRITTEN BY THE ML SIDE AND NOT COMPILED OR RUN (no Dart SDK was available):
// treat it as a precise specification in Dart syntax. Run adaboost_abstain_test.dart
// against adaboost_test_vectors.json; if every case passes, the port is exact.
//
// Where to put it in the app:  app/lib/ml/adaboost_abstain.dart
// Model file:                  app/assets/models/model.json  (list it in pubspec.yaml)
//
// The rule (identical to ml/src/export/flutter_export.py: score_from_spec):
//   total = bias
//   for every stump: v = features[stump.feature]
//       a missing value (null or NaN) adds nothing
//       total += alpha   if v >= threshold
//       total -= alpha   otherwise
//   probability = 1 / (1 + exp(-clamp(probabilityScale * total, -500, 500)))
// The recording is "abnormal" when probability > the threshold in bundle.json.
//
// NOTE: this class is only the last step. The 124 features must first be computed
// from the audio exactly as the Python code does (see docs/flutter_deployment_proposal.md).

import 'dart:convert';
import 'dart:math' as math;

/// One decision stump: looks at one feature and votes +alpha or -alpha.
class Stump {
  const Stump(this.feature, this.threshold, this.alpha);

  final int feature;
  final double threshold;
  final double alpha;
}

class AdaBoostAbstain {
  AdaBoostAbstain({
    required this.bias,
    required this.probabilityScale,
    required this.nFeatures,
    required this.stumps,
  });

  /// Builds the model from the text of model.json.
  factory AdaBoostAbstain.fromJson(String source) {
    final map = jsonDecode(source) as Map<String, dynamic>;
    final stumps = (map['stumps'] as List<dynamic>)
        .map((dynamic s) => Stump(
              (s['feature'] as num).toInt(),
              (s['threshold'] as num).toDouble(),
              (s['alpha'] as num).toDouble(),
            ))
        .toList();
    return AdaBoostAbstain(
      bias: (map['bias'] as num).toDouble(),
      probabilityScale: (map['probability_scale'] as num).toDouble(),
      nFeatures: (map['n_features'] as num).toInt(),
      stumps: stumps,
    );
  }

  final double bias;
  final double probabilityScale;
  final int nFeatures;
  final List<Stump> stumps;

  /// H(x): the sum of the votes. Missing values (null or NaN) abstain.
  double decisionFunction(List<double?> features) {
    if (features.length != nFeatures) {
      throw ArgumentError(
          'expected $nFeatures features, got ${features.length}');
    }
    var total = bias;
    for (final s in stumps) {
      final v = features[s.feature];
      if (v == null || v.isNaN) continue;
      total += v >= s.threshold ? s.alpha : -s.alpha;
    }
    return total;
  }

  /// Probability that the recording is abnormal, between 0 and 1.
  double probability(List<double?> features) {
    final z = (probabilityScale * decisionFunction(features))
        .clamp(-500.0, 500.0)
        .toDouble();
    return 1.0 / (1.0 + math.exp(-z));
  }
}
