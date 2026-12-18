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

import org.apache.spark.sql.{AuronQueryTest, DataFrame}
import org.apache.spark.sql.auron.{NativeConverters, Shims}
import org.apache.spark.sql.auron.codegen.FallbackExpressionPayload
import org.apache.spark.sql.catalyst.expressions.{Add, Alias, AttributeReference, Cast, Expression, FromUnixTime, GreaterThan, If, Literal, Stack, Upper}
import org.apache.spark.sql.execution.{FilterExec, ProjectExec}
import org.apache.spark.sql.execution.aggregate.BaseAggregateExec
import org.apache.spark.sql.execution.auron.plan.{NativeAggBase, NativeFilterExec, NativeGenerateBase, NativeProjectBase}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.{BooleanType, DataType, DoubleType, FloatType, IntegerType, StringType, StructType}

import org.apache.auron.protobuf.{PhysicalExprNode, ScalarFunction}
import org.apache.auron.spark.configuration.SparkAuronConfiguration
import org.apache.auron.util.AuronTestUtils

class NativeConvertersSuite
    extends AuronQueryTest
    with BaseAuronSQLSuite
    with AuronSQLTestHelper {

  @sparkver("3.0 / 3.1 / 3.2 / 3.3 / 3.4 / 3.5")
  private def checkCollationAwareHashConversion(): Unit = {}

  @sparkver("4.0 / 4.1 / 4.2")
  private def checkCollationAwareHashConversion(): Unit = {
    import org.apache.spark.sql.catalyst.expressions.CollationAwareMurmur3Hash
    import org.apache.spark.sql.types.{ArrayType, MapType, StructField, StructType}

    for (collation <- Seq("UTF8_BINARY", "UTF8_LCASE", "UTF8_BINARY_RTRIM", "UNICODE")) {
      val stringType = StringType(collation)
      val dataTypes = Seq(
        stringType,
        ArrayType(stringType),
        StructType(Seq(StructField("s", stringType))),
        MapType(StringType, stringType),
        MapType(stringType, IntegerType),
        ArrayType(StructType(Seq(StructField("s", stringType)))))
      for (dataType <- dataTypes; seed <- Seq(42, 7); isPruningExpr <- Seq(false, true)) {
        val expr = CollationAwareMurmur3Hash(Seq(AttributeReference("key", dataType)()), seed)
        var fallbackCalled = false
        val converted = NativeConverters.convertExprWithFallback(
          expr,
          isPruningExpr,
          e => {
            assert(e == expr)
            fallbackCalled = true
            org.apache.auron.protobuf.PhysicalExprNode.getDefaultInstance
          })
        if (collation == "UTF8_BINARY" && seed == 42) {
          assert(!fallbackCalled)
          assert(converted.getScalarFunction.getName == "Spark_Murmur3Hash")
        } else {
          assert(fallbackCalled)
        }
      }
    }
  }

  test("collation-aware hash conversion preserves binary equality and fallback") {
    checkCollationAwareHashConversion()
  }

  private def dateTimeExpressions: Seq[Expression] = {
    val functions = Seq(
      "year(date'2024-03-15')",
      "month(date'2024-03-15')",
      "dayofmonth(date'2024-03-15')",
      "dayofyear(date'2024-03-15')",
      "dayofweek(date'2024-03-15')",
      "weekofyear(date'2024-03-15')",
      "quarter(date'2024-03-15')",
      "hour(timestamp'2024-03-15 14:30:45')",
      "minute(timestamp'2024-03-15 14:30:45')",
      "second(timestamp'2024-03-15 14:30:45')",
      "last_day(date'2024-03-15')",
      "next_day(date'2024-03-15', 'MON')",
      "datediff(date'2024-03-15', date'2024-03-01')",
      "date_add(date'2024-03-15', 1)",
      "date_sub(date'2024-03-15', 1)",
      "add_months(date'2024-03-15', 1)",
      "months_between(timestamp'2024-03-15 14:30:45', timestamp'2024-02-15 14:30:45')",
      "from_unixtime(0)",
      "date_trunc('day', timestamp'2024-03-15 14:30:45')") ++
      (if (AuronTestUtils.isSparkV30OrGreater) Seq("make_date(2024, 3, 15)") else Nil) ++
      (if (AuronTestUtils.isSparkV31OrGreater) {
         Seq("unix_date(date'2024-03-15')", "date_from_unix_date(1)")
       } else Nil)
    functions.map { function =>
      sql(s"select $function").queryExecution.analyzed.expressions.head.children.head
    }
  }

  private def assertIntervalWrapper(expr: Expression): Unit = {
    val converted = NativeConverters.convertExprWithFullFallback(expr)
    assert(converted.hasSparkUdfWrapperExpr, converted)
    val wrapper = converted.getSparkUdfWrapperExpr
    assert(wrapper.getParamsCount == expr.references.size, wrapper)
    (0 until wrapper.getParamsCount).foreach { index =>
      assert(wrapper.getParams(index).hasColumn, wrapper)
    }
    val (bound, payload) =
      NativeConverters.deserializeExpression[Expression, FallbackExpressionPayload](
        wrapper.getSerialized.toByteArray)
    assert(payload.inputSchema.length == wrapper.getParamsCount, payload)
    assert(NativeConverters.hasTimestampDayTimeInterval(bound), bound)
    assert(bound.references.isEmpty, bound)
    assert(bound.find(_.isInstanceOf[NativeConverters.NativeExprWrapperBase]).isEmpty, bound)
  }

  private def assertIntervalOperator(
      df: DataFrame,
      native: Boolean,
      filter: Boolean = false): Unit = {
    val plan = df.queryExecution.executedPlan
    val operators = collect(plan) {
      case p @ (_: NativeProjectBase | _: NativeFilterExec)
          if p.expressions.exists(NativeConverters.hasTimestampDayTimeInterval) =>
        (true, p.isInstanceOf[NativeFilterExec])
      case p @ (_: ProjectExec | _: FilterExec)
          if p.expressions.exists(NativeConverters.hasTimestampDayTimeInterval) =>
        (false, p.isInstanceOf[FilterExec])
    }
    assert(
      operators.nonEmpty && operators.forall { case (isNative, isFilter) =>
        isNative == native && isFilter == filter
      },
      plan)
  }

  private def assertInvalidCast(f: => Any): Unit = {
    val error = intercept[Exception](f)
    val messages = Iterator
      .iterate(error: Throwable)(_.getCause)
      .takeWhile(_ != null)
      .map(_.toString)
      .mkString("\n")
    assert(messages.contains("CAST_INVALID_INPUT"), messages)
  }

  test("timestamp plus one day preserves local time across daylight saving transitions") {
    if (AuronTestUtils.isSparkV32OrGreater) {
      // Keep the timestamp addition above the shuffle so it is evaluated at runtime.
      val query = """
        |SELECT ts + INTERVAL '1' DAY AS ts
        |FROM (
        |  SELECT /*+ REPARTITION(1) */ ts
        |  FROM VALUES
        |    (TIMESTAMP '2024-03-09 12:00:00'),
        |    (TIMESTAMP '2024-11-02 12:00:00')
        |  AS t(ts)
        |)
        |""".stripMargin
      for (zone <- Seq("UTC", "America/Los_Angeles"); fallbackEnabled <- Seq("false", "true")) {
        withSQLConf(
          SQLConf.SESSION_LOCAL_TIMEZONE.key -> zone,
          "spark.auron.udf.singleChildFallback.enabled" -> fallbackEnabled) {
          val df = checkSparkAnswer(query)
          assertIntervalOperator(
            df,
            native = Shims.get.shimVersion == "spark-3.5" && fallbackEnabled == "true")
        }
      }
    }
  }

  test("timestamp interval conversion is restricted to the whole-expression entry point") {
    if (AuronTestUtils.isSparkV32OrGreater) {
      withSQLConf(SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC") {
        val addition = sql("""
          |SELECT from_utc_timestamp(ts, 'UTC') + INTERVAL '2' MINUTE
          |FROM VALUES (TIMESTAMP '2026-01-01 12:00:00') AS t(ts)
          |""".stripMargin).queryExecution.analyzed.expressions.head.children.head
        val computedInterval = sql("""
          |SELECT ts + CAST(s AS INTERVAL DAY TO SECOND)
          |FROM VALUES (TIMESTAMP '2026-01-01 12:00:00', '0 00:02:00') AS t(ts, s)
          |""".stripMargin).queryExecution.analyzed.expressions.head.children.head

        for (fallbackEnabled <- Seq("false", "true")) {
          withSQLConf("spark.auron.udf.singleChildFallback.enabled" -> fallbackEnabled) {
            val ordinaryConverters = Seq[Expression => PhysicalExprNode](
              NativeConverters.convertExpr _,
              expr =>
                NativeConverters.convertExprWithFallback(
                  expr,
                  isPruningExpr = false,
                  fallback => fail(s"unexpected fallback: $fallback")))
            for (expr <- Seq(addition, Alias(addition, "shifted")(), computedInterval)) {
              if (expr != computedInterval && Shims.get.shimVersion == "spark-3.5" &&
                fallbackEnabled == "true") {
                assertIntervalWrapper(expr)
              } else {
                intercept[UnsupportedOperationException] {
                  NativeConverters.convertExprWithFullFallback(expr)
                }
              }
              ordinaryConverters.foreach { convert =>
                intercept[UnsupportedOperationException](convert(expr))
              }
              var pruningFallback = false
              val pruned = NativeConverters.convertExprWithFallback(
                expr,
                isPruningExpr = true,
                e => {
                  assert(e == (if (expr == computedInterval) computedInterval else addition))
                  pruningFallback = true
                  PhysicalExprNode.getDefaultInstance
                })
              assert(pruningFallback)
              assert(pruned == PhysicalExprNode.getDefaultInstance)
            }
            if (Shims.get.shimVersion == "spark-3.5" && fallbackEnabled == "true") {
              val unknownParent = Upper(Cast(addition, StringType, Some("UTC")))
              val error = intercept[UnsupportedOperationException] {
                NativeConverters.convertExprWithFullFallback(unknownParent)
              }
              assert(error.getMessage.contains("Upper"), error)
            }
          }
        }
      }
    }
  }

  test("filter evaluates a complete timestamp bound with Spark interval semantics") {
    if (AuronTestUtils.isSparkV32OrGreater) {
      val query = """
          |SELECT ts
          |FROM VALUES (array(TIMESTAMP '2026-01-01 12:00:00',
          |                   TIMESTAMP '2026-01-01 12:00:00.000001',
          |                   CAST(NULL AS TIMESTAMP))) AS v(samples)
          |LATERAL VIEW OUTER explode(samples) x AS ts
          |WHERE ts + INTERVAL '2' MINUTE <= TIMESTAMP '2026-01-01 12:02:00'
          |""".stripMargin
      for (fallbackEnabled <- Seq("false", "true")) {
        withSQLConf(
          SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC",
          "spark.auron.udf.singleChildFallback.enabled" -> fallbackEnabled) {
          val df = checkSparkAnswer(query)
          checkAnswer(df, sql("SELECT TIMESTAMP '2026-01-01 12:00:00'"))
          assertIntervalOperator(
            df,
            native = Shims.get.shimVersion == "spark-3.5" && fallbackEnabled == "true",
            filter = true)
        }
      }
    }
  }

  test("timestamp interval wrappers preserve TRY and conditional evaluation boundaries") {
    if (Shims.get.shimVersion == "spark-3.5") {
      val addition = "CAST(s AS TIMESTAMP) + INTERVAL '1' DAY"
      val sentinel = "TIMESTAMP '2000-01-01 00:00:00'"
      val expressions = Seq(
        "try_add(CAST(s AS TIMESTAMP), INTERVAL '1' DAY)",
        "try_cast(s AS TIMESTAMP) + INTERVAL '1' DAY",
        s"CASE WHEN s = 'invalid' THEN $sentinel ELSE $addition END",
        s"IF(s = 'invalid', $sentinel, $addition)",
        s"COALESCE(CASE WHEN s = 'invalid' THEN $sentinel END, $addition)",
        s"s = 'invalid' OR $addition > $sentinel",
        s"s <> 'invalid' AND $addition > $sentinel")
      for (expression <- expressions; fallbackEnabled <- Seq("false", "true")) {
        withSQLConf(
          SQLConf.ANSI_ENABLED.key -> "true",
          SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC",
          "spark.auron.udf.singleChildFallback.enabled" -> fallbackEnabled) {
          val df = checkSparkAnswer(s"""
            |SELECT $expression AS result
            |FROM VALUES (array('invalid', '2026-01-01 12:00:00',
            |                   CAST(NULL AS STRING))) AS v(samples)
            |LATERAL VIEW OUTER explode(samples) x AS s
            |""".stripMargin)
          assertIntervalOperator(df, native = fallbackEnabled == "true")
        }
      }
    }
  }

  test("adjacent interval projections preserve TRY and IF with grouped fallback") {
    if (Shims.get.shimVersion == "spark-3.5") {
      withSQLConf(
        SQLConf.ANSI_ENABLED.key -> "true",
        SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC",
        "spark.auron.udf.singleChildFallback.enabled" -> "true",
        "spark.auron.udf.fallback.evalMode" -> "grouped_fused") {
        val df = checkSparkAnswer("""
          |SELECT try_add(CAST(s AS TIMESTAMP), INTERVAL '1' DAY),
          |       IF(valid, CAST(s AS TIMESTAMP) + INTERVAL '1' DAY, TIMESTAMP '2000-01-01')
          |FROM VALUES (map('invalid', false, '2026-01-01 12:00:00', true)) AS v(samples)
          |LATERAL VIEW OUTER explode(samples) x AS s, valid
          |""".stripMargin)
        assertIntervalOperator(df, native = true)
      }
    }
  }

  test("timestamp interval TRY handles overflow without suppressing ordinary cast errors") {
    if (Shims.get.shimVersion == "spark-3.5") {
      for (fallbackEnabled <- Seq("false", "true")) {
        withSQLConf(
          SQLConf.ANSI_ENABLED.key -> "true",
          SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC",
          "spark.auron.udf.singleChildFallback.enabled" -> fallbackEnabled) {
          val df = checkSparkAnswer("""
            |SELECT try_add(timestamp_micros(us), INTERVAL '1' SECOND) AS result
            |FROM VALUES (array(0L, 9223372036854775807L,
            |                   CAST(NULL AS BIGINT))) AS v(samples)
            |LATERAL VIEW OUTER explode(samples) x AS us
            |""".stripMargin)
          assertIntervalOperator(df, native = fallbackEnabled == "true")
          val casts = Seq(
            "CAST(s AS TIMESTAMP)" -> "2026-01-01 12:00:00",
            "try_cast(CAST(s AS BIGINT) AS TIMESTAMP)" -> "0")
          for ((cast, valid) <- casts) {
            val query = s"""
              |SELECT $cast + INTERVAL '1' DAY AS result
              |FROM VALUES (array('invalid', '$valid')) AS v(samples)
              |LATERAL VIEW OUTER explode(samples) x AS s
              |""".stripMargin
            for (enabled <- Seq("false", "true")) {
              // Disable AQE to inspect the converted plan before the expected failure.
              withSQLConf(
                "spark.auron.enable" -> enabled,
                SQLConf.ADAPTIVE_EXECUTION_ENABLED.key -> "false") {
                val invalid = sql(query)
                assertIntervalOperator(
                  invalid,
                  native = enabled == "true" && fallbackEnabled == "true")
                assertInvalidCast(invalid.collect())
              }
            }
            withSQLConf(SQLConf.ANSI_ENABLED.key -> "false") {
              assertIntervalOperator(checkSparkAnswer(query), native = fallbackEnabled == "true")
            }
          }
        }
      }
    }
  }

  test("filter skips interval casts after false or null conjuncts") {
    if (Shims.get.shimVersion == "spark-3.5") {
      withSQLConf(
        SQLConf.ANSI_ENABLED.key -> "true",
        SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC",
        "spark.auron.udf.singleChildFallback.enabled" -> "true") {
        val df = checkSparkAnswer("""
          |SELECT s
          |FROM VALUES (array('bad-null', 'bad-false', '2026-01-01 12:00:00')) AS v(samples)
          |LATERAL VIEW OUTER explode(samples) x AS s
          |WHERE (CASE WHEN s = 'bad-null' THEN CAST(NULL AS BOOLEAN)
          |            ELSE s <> 'bad-false' END)
          |  AND CAST(s AS TIMESTAMP) + INTERVAL '1' DAY > TIMESTAMP '2026-01-01 00:00:00'
          |""".stripMargin)
        assertIntervalOperator(df, native = true, filter = true)
        val bareColumn = checkSparkAnswer("""
          |SELECT s
          |FROM VALUES (map('bad-null', NULL, 'bad-false', false, '2026-01-01', true)) AS v(samples)
          |LATERAL VIEW OUTER explode(samples) x AS s, valid
          |WHERE valid AND CAST(s AS TIMESTAMP) + INTERVAL '1' DAY > TIMESTAMP '2026-01-01'
          |""".stripMargin)
        assertIntervalOperator(bareColumn, native = true, filter = true)
        for (enabled <- Seq("false", "true")) {
          // Check the converted plan before deliberately triggering the cast error.
          withSQLConf(
            "spark.auron.enable" -> enabled,
            SQLConf.ADAPTIVE_EXECUTION_ENABLED.key -> "false") {
            val invalid = sql("""
              |SELECT s FROM VALUES (array('invalid', '1')) AS v(samples)
              |LATERAL VIEW OUTER explode(samples) x AS s
              |WHERE CAST(s AS BIGINT) > 0
              |  AND timestamp_micros(CASE WHEN s = 'invalid' THEN 0L
              |                           ELSE CAST(s AS BIGINT) END) + INTERVAL '1' DAY
              |      >= TIMESTAMP '1970-01-01 00:00:00'
              |""".stripMargin)
            assertIntervalOperator(invalid, native = enabled == "true", filter = true)
            assertInvalidCast(invalid.collect())
          }
        }
      }
    }
  }

  test("aggregates keep interval evaluation with their arguments and filters") {
    if (Shims.get.shimVersion == "spark-3.5") {
      withSQLConf(
        SQLConf.ANSI_ENABLED.key -> "true",
        SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC",
        "spark.auron.udf.singleChildFallback.enabled" -> "true") {
        val addition = "CAST(s AS TIMESTAMP) + INTERVAL '1' DAY"
        val guarded = "try_add(CAST(s AS TIMESTAMP), INTERVAL '1' DAY)"
        for (aggregate <- Seq(
            s"count($guarded)",
            s"max($guarded)",
            s"max($addition) FILTER (WHERE s <> 'invalid')",
            s"count(*) FILTER (WHERE $guarded >= TIMESTAMP '2026-01-02 00:00:00')")) {
          val df = checkSparkAnswer(s"""
            |SELECT $aggregate
            |FROM VALUES (array('invalid', '2026-01-01 12:00:00',
            |                   CAST(NULL AS STRING))) AS v(samples)
            |LATERAL VIEW OUTER explode(samples) x AS s
            |""".stripMargin)
          val plan = df.queryExecution.executedPlan
          assert(
            collectFirst(plan) {
              case a: BaseAggregateExec
                  if a.aggregateExpressions.exists(
                    NativeConverters.hasTimestampDayTimeInterval) =>
                a
            }.isDefined,
            plan)
          assert(
            collectFirst(plan) {
              case p: NativeProjectBase
                  if p.expressions.exists(NativeConverters.hasTimestampDayTimeInterval) =>
                p
            }.isEmpty,
            plan)
        }
        // A non-null count argument is not evaluated and may still use native aggregation.
        // Keep a grouping key so pruning the count argument leaves a native-convertible input.
        val count = checkSparkAnswer("""
          |SELECT k, count(timestamp_micros(id) + INTERVAL '1' DAY)
          |FROM VALUES (0L, 1), (1L, 1), (2L, 2) AS t(id, k)
          |GROUP BY k
          |""".stripMargin)
        assert(
          collectFirst(count.queryExecution.executedPlan) { case a: NativeAggBase =>
            a
          }.isDefined,
          count.queryExecution.executedPlan)
      }
    }
  }

  test("Spark UDTF fallback preserves interval TRY and conditional boundaries") {
    if (Shims.get.shimVersion == "spark-3.5") {
      withSQLConf(
        SQLConf.ANSI_ENABLED.key -> "true",
        SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC",
        "spark.auron.udf.singleChildFallback.enabled" -> "true") {
        val df = checkSparkAnswer("""
          |SELECT shifted
          |FROM VALUES (array('invalid', '2026-01-01 12:00:00',
          |                   CAST(NULL AS STRING))) AS v(samples)
          |LATERAL VIEW OUTER explode(samples) x AS s
          |LATERAL VIEW stack(2,
          |  IF(s = 'invalid', CAST(NULL AS TIMESTAMP), CAST(s AS TIMESTAMP) + INTERVAL '1' DAY),
          |  try_add(CAST(s AS TIMESTAMP), INTERVAL '1' DAY)) y AS shifted
          |""".stripMargin)
        val plan = df.queryExecution.executedPlan
        val generator = collect(plan) { case g: NativeGenerateBase => g.expressions }.flatten
          .collectFirst { case stack: Stack => stack }
          .getOrElse(fail(plan.toString))
        assert(NativeConverters.hasTimestampDayTimeInterval(generator), generator)
        assert(generator.find(_.isInstanceOf[If]).isDefined, generator)
        assert(generator.find(_.getClass.getSimpleName == "TryEval").isDefined, generator)
        assert(generator.references.size == 1, generator)
        assert(generator.find(_.isInstanceOf[NativeConverters.NativeExprWrapperBase]).isEmpty)
      }
    }
  }

  test("datetime native conversion is disabled by default") {
    assert(!SparkAuronConfiguration.ENABLE_NATIVE_DATETIME_FUNCTIONS.defaultValue())
    assert(!NativeConverters.nativeDateTimeFunctionsEnabled)
    withSQLConf(
      "spark.auron.udf.singleChildFallback.enabled" -> "true",
      "spark.auron.datetime.extract.enabled" -> "true") {
      dateTimeExpressions.foreach { expr =>
        assert(NativeConverters.convertExpr(expr).hasSparkUdfWrapperExpr)
      }
    }
  }

  test("datetime expressions fall back for regular and pruning conversion when disabled") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "false",
      "spark.auron.datetime.extract.enabled" -> "true") {
      for (expr <- dateTimeExpressions; isPruningExpr <- Seq(false, true)) {
        var fallbackCalled = false
        NativeConverters.convertExprWithFallback(
          expr,
          isPruningExpr,
          e => {
            assert(e == expr)
            fallbackCalled = true
            org.apache.auron.protobuf.PhysicalExprNode.getDefaultInstance
          })
        assert(fallbackCalled)
      }
      assert(NativeConverters.convertExpr(Literal(1)).hasLiteral)
    }
  }

  test("datetime expressions keep their native conversion when enabled") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.datetime.extract.enabled" -> "true",
      SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC") {
      dateTimeExpressions.foreach { expr =>
        val converted = NativeConverters.convertExpr(expr)
        assert(converted.hasScalarFunction || converted.hasTryCast)
      }
    }
  }

  test("datetime master switch does not override the time-part extract switch") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.datetime.extract.enabled" -> "false",
      "spark.auron.udf.singleChildFallback.enabled" -> "true") {
      dateTimeExpressions
        .filter(e => Seq("Hour", "Minute", "Second").contains(e.getClass.getSimpleName))
        .foreach { expr =>
          assert(NativeConverters.convertExpr(expr).hasSparkUdfWrapperExpr)
        }
    }
  }

  private def assertTrimmedCast(rawValue: String, targetType: DataType): Unit = {
    val expr = Cast(Literal.create(rawValue, StringType), targetType)
    val nativeExpr = NativeConverters.convertExpr(expr)

    assert(nativeExpr.hasTryCast)
    val childExpr = nativeExpr.getTryCast.getExpr
    assert(childExpr.hasScalarFunction)
    val scalarFn = childExpr.getScalarFunction
    assert(scalarFn.getFun == ScalarFunction.Trim)
    assert(scalarFn.getArgsCount == 1 && scalarFn.getArgs(0).hasLiteral)
  }

  private def fromUnixTimeExpression(call: String): Expression =
    sql(s"select $call from range(1)").queryExecution.analyzed.expressions.head.children.head

  test("from_unixtime guards column values and directly converts safe constants") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.udf.singleChildFallback.enabled" -> "true",
      "spark.sql.legacy.timeParserPolicy" -> "CORRECTED") {
      for (zone <- Seq("UTC", "+08:00", "UTC-07:00", "GMT+8");
        format <- Seq("yyyy-MM-dd HH:mm:ss", "yyyy-MM-dd", "yyyyMMdd")) {
        withSQLConf(SQLConf.SESSION_LOCAL_TIMEZONE.key -> zone) {
          val guarded =
            NativeConverters.convertExpr(fromUnixTimeExpression(s"from_unixtime(id, '$format')"))
          assert(guarded.hasCase)
          val native = guarded.getCase.getWhenThenExpr(1).getThenExpr
          assert(native.getScalarFunction.getName == "Spark_FromUnixTime")
          assert(guarded.getCase.getElseExpr.hasSparkUdfWrapperExpr)
          val constant =
            NativeConverters.convertExpr(fromUnixTimeExpression(s"from_unixtime(-1L, '$format')"))
          assert(constant.getScalarFunction.getName == "Spark_FromUnixTime")
        }
      }
    }
  }

  test("from_unixtime falls back outside the supported format policy timezone and inputs") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.udf.singleChildFallback.enabled" -> "true",
      "spark.sql.legacy.timeParserPolicy" -> "EXCEPTION",
      SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC") {
      val calls = Seq(
        "from_unixtime(id, cast(id as string))",
        "from_unixtime(id, 'yyyy')",
        "from_unixtime(id, '')",
        "from_unixtime(cast(id as double))",
        "from_unixtime(cast(cast(id as string) as bigint))",
        "from_unixtime(id + 1)",
        "from_unixtime(9223372036854775807L)",
        "from_unixtime(-9223372036854775808L)")
      calls.foreach { call =>
        assert(NativeConverters.convertExpr(fromUnixTimeExpression(call)).hasSparkUdfWrapperExpr)
      }
      for (zone <- Seq("Asia/Shanghai", "America/Los_Angeles", "PST")) {
        withSQLConf(SQLConf.SESSION_LOCAL_TIMEZONE.key -> zone) {
          assert(
            NativeConverters
              .convertExpr(fromUnixTimeExpression("from_unixtime(id)"))
              .hasSparkUdfWrapperExpr)
        }
      }
      for (policy <- Seq("LEGACY", "legacy")) {
        withSQLConf("spark.sql.legacy.timeParserPolicy" -> policy) {
          assert(
            NativeConverters
              .convertExpr(fromUnixTimeExpression("from_unixtime(id)"))
              .hasSparkUdfWrapperExpr)
        }
      }
    }
  }

  test("from_unixtime keeps unsafe casts inside Spark fallback") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.udf.singleChildFallback.enabled" -> "true",
      SQLConf.ANSI_ENABLED.key -> "true") {
      for (call <- Seq(
          "from_unixtime(cast(cast(id as string) as bigint))",
          "concat(from_unixtime(cast(cast(id as string) as bigint)), 'suffix')")) {
        val converted = NativeConverters.convertExpr(fromUnixTimeExpression(call))
        val fallback = if (converted.hasSparkUdfWrapperExpr) {
          converted
        } else {
          converted.getScalarFunction.getArgs(0)
        }
        assert(fallback.hasSparkUdfWrapperExpr)
        val wrapper = fallback.getSparkUdfWrapperExpr
        val (bound, _) = NativeConverters.deserializeExpression[Expression, StructType](
          wrapper.getSerialized.toByteArray)
        assert(bound.find(_.isInstanceOf[Cast]).isDefined)
        assert(wrapper.getParamsCount == 1)
        assert(wrapper.getParams(0).hasColumn)
      }
    }
  }

  test("from_unixtime fallback keeps sibling expressions native") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.udf.singleChildFallback.enabled" -> "true",
      "spark.sql.legacy.timeParserPolicy" -> "CORRECTED",
      SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC") {
      val expr = sql("""select
          |  format_string('%s %s', from_unixtime(id + 1L, upper(payload)), sha2(payload, 256))
          |from (select id, cast(id as string) as payload from range(1)) t""".stripMargin).queryExecution.analyzed.expressions.head.children.head
      val converted = NativeConverters.convertExpr(expr)
      assert(converted.hasSparkUdfWrapperExpr)
      val wrapper = converted.getSparkUdfWrapperExpr
      val (bound, _) = NativeConverters.deserializeExpression[Expression, StructType](
        wrapper.getSerialized.toByteArray)
      assert(bound.collect { case e: FromUnixTime => e }.exists { e =>
        e.sec.isInstanceOf[Add] && e.format.isInstanceOf[Upper]
      })
      assert(wrapper.getParamsCount == 3)
      assert(wrapper.getParams(2).getScalarFunction.getName == "Spark_Sha256")
    }
  }

  test("from_unixtime invalid or null constant formats require Spark operator fallback") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.udf.singleChildFallback.enabled" -> "true",
      "spark.sql.legacy.timeParserPolicy" -> "CORRECTED",
      SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC") {
      for (call <- Seq(
          "from_unixtime(id, 'invalid')",
          "concat(from_unixtime(id, 'invalid'), 'suffix')",
          "from_unixtime(id, cast(null as string))",
          "concat(from_unixtime(id, cast(null as string)), 'suffix')")) {
        val error = intercept[UnsupportedOperationException] {
          NativeConverters.convertExpr(fromUnixTimeExpression(call))
        }
        assert(error.getMessage.contains("constant format requires Spark execution"))
      }
    }
  }

  test("from_unixtime column guards require expression fallback and skip pruning conversion") {
    withSQLConf(
      "spark.auron.enableNativeDateTimeFunctions" -> "true",
      "spark.auron.udf.singleChildFallback.enabled" -> "false",
      "spark.sql.legacy.timeParserPolicy" -> "CORRECTED",
      SQLConf.SESSION_LOCAL_TIMEZONE.key -> "UTC") {
      val expr = fromUnixTimeExpression("from_unixtime(id)")
      intercept[NotImplementedError](NativeConverters.convertExpr(expr))
      assert(
        NativeConverters
          .convertExpr(fromUnixTimeExpression("from_unixtime(0)"))
          .hasScalarFunction)
      withSQLConf("spark.auron.udf.singleChildFallback.enabled" -> "true") {
        var fallbackCalled = false
        NativeConverters.convertExprWithFallback(
          expr,
          isPruningExpr = true,
          _ => {
            fallbackCalled = true
            org.apache.auron.protobuf.PhysicalExprNode.getDefaultInstance
          })
        assert(fallbackCalled)
      }
    }
  }

  private def assertNonTrimmedCast(rawValue: String, targetType: DataType): Unit = {
    val expr = Cast(Literal.create(rawValue, StringType), targetType)
    val nativeExpr = NativeConverters.convertExpr(expr)

    assert(nativeExpr.hasTryCast)
    val childExpr = nativeExpr.getTryCast.getExpr
    assert(!childExpr.hasScalarFunction)
    assert(childExpr.hasLiteral)
  }

  test("cast from string to numeric adds trim wrapper before native cast when enabled") {
    withSQLConf("spark.auron.cast.trimString" -> "true") {
      assertTrimmedCast(" 42 ", IntegerType)
    }
  }

  test("cast from string to boolean adds trim wrapper before native cast when enabled") {
    withSQLConf("spark.auron.cast.trimString" -> "true") {
      assertTrimmedCast(" true ", BooleanType)
    }
  }

  test("cast trim disabled via auron conf") {
    withSQLConf("spark.auron.cast.trimString" -> "false") {
      assertNonTrimmedCast(" 42 ", IntegerType)
    }
  }

  test("cast trim disabled via auron conf for boolean cast") {
    withSQLConf("spark.auron.cast.trimString" -> "false") {
      assertNonTrimmedCast(" true ", BooleanType)
    }
  }

  test("cast with non-string child remains unchanged") {
    val expr = Cast(Literal(1.5), IntegerType)
    val nativeExpr = NativeConverters.convertExpr(expr)

    assert(nativeExpr.hasTryCast)
    val childExpr = nativeExpr.getTryCast.getExpr
    assert(!childExpr.hasScalarFunction)
    assert(childExpr.hasLiteral)
  }

  test("float scan pruning keeps column and literal comparisons") {
    val comparisons = Seq(
      GreaterThan(AttributeReference("d", DoubleType)(), Literal(100.0)),
      GreaterThan(AttributeReference("f", FloatType)(), Literal(100.0f)))

    comparisons.foreach { expr =>
      val pruning = NativeConverters.convertScanPruningExpr(expr).getBinaryExpr
      assert(pruning.getL.hasColumn)
      assert(pruning.getR.hasLiteral)

      val rowFilter = NativeConverters.convertExpr(expr).getBinaryExpr
      assert(rowFilter.getL.getScalarFunction.getName == "Spark_NormalizeNanAndZero")
      assert(rowFilter.getR.getScalarFunction.getName == "Spark_NormalizeNanAndZero")
    }
  }
}
