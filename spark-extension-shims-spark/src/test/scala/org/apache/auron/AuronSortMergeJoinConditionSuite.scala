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
import org.apache.spark.sql.auron.Shims
import org.apache.spark.sql.catalyst.expressions.{And, LessThan}
import org.apache.spark.sql.catalyst.plans.ExistenceJoin
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.auron.plan.NativeSortMergeJoinBase
import org.apache.spark.sql.execution.joins.SortMergeJoinExec

import org.apache.auron.util.AuronTestUtils

class AuronSortMergeJoinConditionSuite extends AuronJoinConditionTestBase {
  private def withSortMergeJoin(f: => Unit): Unit = withSortMergeJoinConf(withJoinInputs(f))

  private def withSortMergeJoinConf(f: => Unit): Unit = {
    withSparkConf("spark.auron.forceShuffledHashJoin" -> "false") {
      withSQLConf(
        "spark.sql.adaptive.enabled" -> "false",
        "spark.sql.autoBroadcastJoinThreshold" -> "-1",
        "spark.sql.shuffle.partitions" -> "2") {
        f
      }
    }
  }

  for (joinType <- Seq(
      "inner",
      "left outer",
      "right outer",
      "full outer",
      "left semi",
      "left anti")) {
    test(s"SMJ $joinType evaluates residual conditions before marking matches") {
      withSortMergeJoin {
        checkJoinPlan(
          s"""
            |SELECT /*+ MERGE(l, r) */ *
            |FROM condition_left l $joinType JOIN condition_right r
            |ON l.k = r.k AND l.v < r.v
            |""".stripMargin,
          _.isInstanceOf[NativeSortMergeJoinBase])
      }
    }
  }

  test("SMJ existence condition and condition-only columns") {
    withSortMergeJoin {
      // OR preserves an ExistenceJoin without projecting EXISTS, unsupported by Spark 3.0.
      for (predicate <- Seq("EXISTS", "NOT EXISTS")) {
        checkJoinPlan(
          s"""
            |SELECT l.k FROM condition_left l
            |WHERE l.k = 3 OR $predicate (
            |  SELECT 1 FROM condition_right r WHERE l.k = r.k AND l.v < r.v)
            |""".stripMargin,
          {
            case join: NativeSortMergeJoinBase =>
              join.productIterator.exists(_.isInstanceOf[ExistenceJoin]) &&
              join.expressions.exists(_.isInstanceOf[LessThan])
            case _ => false
          })
      }
    }
  }

  private def withIntervalJoin(f: => Unit): Unit = {
    if (AuronTestUtils.isSparkV32OrGreater) {
      withSortMergeJoinConf {
        withSQLConf(
          "spark.sql.session.timeZone" -> "UTC",
          "spark.sql.ansi.enabled" -> "true",
          "spark.auron.udf.singleChildFallback.enabled" -> "true")(f)
      }
    }
  }

  private val leftTimes = """
    |VALUES (0, 1, TIMESTAMP '2026-01-02'),
    |       (1, 1, TIMESTAMP '2026-01-02 00:02:00'), (2, 1, TIMESTAMP '2026-01-02 00:02:00.000001'),
    |       (3, 1, TIMESTAMP '2026-01-01 23:59:59.999999'),
    |       (4, 1, TIMESTAMP '2026-01-01'), (5, 1, TIMESTAMP '2025-12-31 23:59:59.999999'),
    |       (6, 1, CAST(NULL AS TIMESTAMP)), (7, 2, TIMESTAMP '2026-01-02'),
    |       (8, 3, TIMESTAMP '2026-01-03 00:00:00.000001') AS l(id, k, ts)
    |""".stripMargin
  private val rightTimes =
    "VALUES (1, TIMESTAMP '2026-01-02'), (2, CAST(NULL AS TIMESTAMP)), " +
      "(3, TIMESTAMP '2026-01-03') AS r(k, ts)"

  private def hasNativeBounds(plan: SparkPlan): Boolean =
    plan.isInstanceOf[NativeSortMergeJoinBase] && plan.expressions.exists(_.isInstanceOf[And])

  test("SMJ evaluates complete timestamp bounds with Spark interval semantics") {
    withIntervalJoin {
      val inputs = s"SELECT /*+ MERGE(l, r) */ l.id FROM $leftTimes JOIN $rightTimes"
      val bounds = Seq(
        ("l.ts >= r.ts AND l.ts <= r.ts + INTERVAL '2' MINUTE", Seq(0, 1, 8)),
        ("l.ts <= r.ts AND l.ts >= r.ts - INTERVAL '1' DAY", Seq(0, 3, 4)))
      for {
        (predicate, expected) <- bounds
        (enabled, fallback) <- Seq((false, false), (true, false), (true, true))
      } {
        withSQLConf(
          "spark.auron.enable" -> enabled.toString,
          "spark.auron.udf.singleChildFallback.enabled" -> fallback.toString) {
          val df = sql(s"$inputs ON l.k = r.k AND $predicate")
          checkAnswer(df, expected.map(Row(_)))
          val plan = df.queryExecution.executedPlan
          val native = enabled && fallback && Shims.get.shimVersion == "spark-3.5"
          assert(plan.find(hasNativeBounds).isDefined == native, plan)
          assert(plan.find(_.isInstanceOf[SortMergeJoinExec]).isEmpty == native, plan)
        }
      }
    }
  }

  test("SMJ interval TRY binds both sides and preserves unmatched outer rows") {
    if (Shims.get.shimVersion == "spark-3.5") {
      withIntervalJoin {
        val noon = "TIMESTAMP '2026-01-01 12:00:00'"
        val timestamps = s"VALUES (1, $noon), (2, $noon) AS t(k, ts)"
        val strings = """
          |VALUES (1, 'invalid'), (1, '2026-01-01 11:59:00'),
          |       (2, 'invalid'), (3, CAST(NULL AS STRING)) AS v(k, s)
          |""".stripMargin
        val addition = "try_add(CAST(v.s AS TIMESTAMP), INTERVAL '2' MINUTE)"
        for {
          joinType <- Seq("INNER", "LEFT OUTER", "RIGHT OUTER", "FULL OUTER")
          (left, right, bound) <- Seq(
            (strings, timestamps, s"$addition >= t.ts"),
            (timestamps, strings, s"t.ts <= $addition"))
        } {
          checkJoinPlan(
            s"SELECT /*+ MERGE(t, v) */ * FROM $left $joinType JOIN $right ON t.k = v.k AND $bound",
            _.isInstanceOf[NativeSortMergeJoinBase])
        }

        // Both bounds require fallback. The invalid cast must still be evaluated inside TRY.
        checkJoinPlan(
          """
            |SELECT /*+ MERGE(l, r) */ l.ts, r.s
            |FROM VALUES (1, TIMESTAMP '2026-01-01 12:00:00'),
            |            (1, TIMESTAMP '2026-01-01 12:01:00.000001') AS l(k, ts)
            |JOIN VALUES (1, TIMESTAMP '2026-01-01 11:59:00', 'invalid'),
            |            (1, TIMESTAMP '2026-01-01 11:59:00', '2025-12-31 12:00:00') AS r(k, ts, s)
            |ON l.k = r.k AND l.ts <= r.ts + INTERVAL '2' MINUTE
            |             AND l.ts <= try_add(CAST(r.s AS TIMESTAMP), INTERVAL '1' DAY)
            |""".stripMargin,
          hasNativeBounds)
      }
    }
  }

  test("SMJ interval conditions fall back for semi anti and existence joins") {
    withIntervalJoin {
      val condition = "l.k = r.k AND l.ts <= r.ts + INTERVAL '2' MINUTE"
      val queries = Seq("LEFT SEMI", "LEFT ANTI").map { joinType =>
        s"SELECT /*+ MERGE(l, r) */ l.id FROM $leftTimes $joinType JOIN $rightTimes ON $condition"
      } :+ s"""
        |SELECT l.id FROM $leftTimes
        |WHERE l.id = 99 OR EXISTS (SELECT 1 FROM $rightTimes WHERE $condition)
        |""".stripMargin
      queries.foreach { query =>
        val plan = checkSparkAnswer(query).queryExecution.executedPlan
        assert(plan.find(_.isInstanceOf[NativeSortMergeJoinBase]).isEmpty, plan)
        assert(plan.find(_.isInstanceOf[SortMergeJoinExec]).isDefined, plan)
      }
    }
  }

  test("SMJ outer residual condition respects the configuration switch") {
    withSortMergeJoin {
      withSQLConf("spark.auron.enable.native.join.condition" -> "false") {
        checkJoinPlan(
          """
            |SELECT /*+ MERGE(l, r) */ *
            |FROM condition_left l LEFT OUTER JOIN condition_right r
            |ON l.k = r.k AND l.v < r.v
            |""".stripMargin,
          _.isInstanceOf[NativeSortMergeJoinBase],
          native = false)
      }
    }
  }
}
