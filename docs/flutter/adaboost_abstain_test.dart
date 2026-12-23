// Parity test: the Dart model must give the same probabilities as the Python model.
// NOT COMPILED OR RUN by the ML side (no Dart SDK available); please run it.
//
// Setup:
//   app/lib/ml/adaboost_abstain.dart                      (the class)
//   app/test/fixtures/model.json                          (copy of ml/artifacts/heart_adaboost/flutter/model.json)
//   app/test/fixtures/adaboost_test_vectors.json          (same folder)
//   app/test/adaboost_abstain_test.dart                   (this file; fix the package name below)
// Run:  flutter test

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:soloscopy/ml/adaboost_abstain.dart'; // <- change 'soloscopy' to the app's package name

void main() {
  final model = AdaBoostAbstain.fromJson(
      File('test/fixtures/model.json').readAsStringSync());
  final vectors = jsonDecode(
          File('test/fixtures/adaboost_test_vectors.json').readAsStringSync())
      as Map<String, dynamic>;
  final tolerance = (vectors['tolerance'] as num).toDouble();
  final threshold = (vectors['threshold'] as num).toDouble();
  final cases = vectors['cases'] as List<dynamic>;

  test('there are test cases', () => expect(cases.length, greaterThan(20)));

  test('probabilities match the Python model', () {
    for (var i = 0; i < cases.length; i++) {
      final c = cases[i] as Map<String, dynamic>;
      final features = (c['features'] as List<dynamic>)
          .map((dynamic v) => v == null ? null : (v as num).toDouble())
          .toList();
      final p = model.probability(features);
      expect(p, closeTo((c['probability'] as num).toDouble(), tolerance),
          reason: 'case $i');
      expect(model.decisionFunction(features),
          closeTo((c['decision_function'] as num).toDouble(), 1e-6),
          reason: 'case $i decision function');
      expect(p > threshold ? 'abnormal' : 'normal', c['label'],
          reason: 'case $i label');
    }
  });

  test('wrong number of features is rejected', () {
    expect(() => model.probability(<double?>[1.0]), throwsArgumentError);
  });
}
