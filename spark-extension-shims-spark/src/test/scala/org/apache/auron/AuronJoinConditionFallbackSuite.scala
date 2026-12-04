/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.auron

import org.apache.spark.sql.Row
import org.apache.spark.sql.execution.auron.plan.{NativeBroadcastJoinBase, NativeShuffledHashJoinBase, NativeSortMergeJoinBase}
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, ShuffledHashJoinExec, SortMergeJoinExec}

import org.apache.auron.util.AuronTestUtils

class AuronJoinConditionFallbackSuite extends AuronJoinConditionTestBase {
  for ((name, hint, sparkJoinClass, nativeJoinClass) <- Seq(
      ("SMJ", "MERGE(l, r)", classOf[SortMergeJoinExec], classOf[NativeSortMergeJoinBase]),
      (
        "SHJ",
        "SHUFFLE_HASH(r)",
        classOf[ShuffledHashJoinExec],
        classOf[NativeShuffledHashJoinBase]),
      (
        "BHJ",
        "BROADCAST(r)",
        classOf[BroadcastHashJoinExec],
        classOf[NativeBroadcastJoinBase]))) {
    test(s"$name falls back when a timestamp interval condition cannot be converted") {
      if (AuronTestUtils.isSparkV32OrGreater) {
        withSparkConf("spark.auron.forceShuffledHashJoin" -> "false") {
          withSQLConf(
            "spark.auron.enable" -> "true",
            "spark.auron.enable.native.join.condition" -> "true",
            "spark.sql.session.timeZone" -> "UTC",
            "spark.sql.adaptive.enabled" -> "false",
            "spark.sql.autoBroadcastJoinThreshold" -> "-1",
            "spark.sql.shuffle.partitions" -> "2") {
            val inputs = s"""
              |SELECT /*+ $hint */ l.id
              |FROM VALUES
              |  (0, 1, TIMESTAMP '2026-01-02 00:00:00'),
              |  (1, 1, TIMESTAMP '2026-01-02 00:02:00'),
              |  (2, 1, TIMESTAMP '2026-01-02 00:02:00.000001'),
              |  (3, 1, TIMESTAMP '2026-01-01 23:59:59.999999'),
              |  (4, 1, TIMESTAMP '2026-01-01 00:00:00'),
              |  (5, 1, TIMESTAMP '2025-12-31 23:59:59.999999'),
              |  (6, 1, CAST(NULL AS TIMESTAMP)),
              |  (7, 2, TIMESTAMP '2026-01-02 00:00:00'),
              |  (8, 3, TIMESTAMP '2026-01-03 00:00:00.000001')
              |AS l(id, k, ts)
              |JOIN VALUES (1, TIMESTAMP '2026-01-02 00:00:00'), (2, CAST(NULL AS TIMESTAMP)),
              |            (3, TIMESTAMP '2026-01-03 00:00:00')
              |AS r(k, ts)
              |ON l.k = r.k AND
              |""".stripMargin
            val bounds = Seq(
              ("l.ts >= r.ts AND l.ts <= r.ts + INTERVAL '2' MINUTE", Seq(0, 1, 8)),
              ("l.ts <= r.ts AND l.ts >= r.ts - INTERVAL '1' DAY", Seq(0, 3, 4)))

            for (fallbackEnabled <- Seq("false", "true")) {
              withSQLConf("spark.auron.udf.singleChildFallback.enabled" -> fallbackEnabled) {
                checkJoinPlan(inputs + "l.ts >= r.ts", join => nativeJoinClass.isInstance(join))
                for ((predicate, expected) <- bounds) {
                  val df = checkSparkAnswer(inputs + predicate)
                  checkAnswer(df, expected.map(Row(_)))
                  val plan = stripAQEPlan(df.queryExecution.executedPlan)
                  assert(
                    plan.collectFirst {
                      case join if sparkJoinClass.isInstance(join) => join
                    }.isDefined,
                    plan.toString)
                  assert(
                    plan.collectFirst {
                      case join @ (_: NativeSortMergeJoinBase | _: NativeShuffledHashJoinBase |
                          _: NativeBroadcastJoinBase) =>
                        join
                    }.isEmpty,
                    plan.toString)
                }
              }
            }
          }
        }
      }
    }
  }
}
