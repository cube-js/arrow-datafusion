// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use super::{format_state_name, Literal};

use crate::{AggregateExpr, PhysicalExpr};
use arrow::array::{Array, ArrayRef, Float64Array, ListArray};
use arrow::datatypes::{DataType, Field};
use datafusion_common::DataFusionError;
use datafusion_common::Result;
use datafusion_common::ScalarValue;
use datafusion_expr::Accumulator;

use std::{any::Any, sync::Arc};

/// PERCENTILE_CONT aggregate expression
#[derive(Debug)]
pub struct PercentileCont {
    name: String,
    input_data_type: DataType,
    percentile: f64,
    expr: Arc<dyn PhysicalExpr>,
    asc: bool,
}

impl PercentileCont {
    /// Create a new [`PercentileCont`] aggregate function.
    pub fn new(
        name: impl Into<String>,
        expr: Vec<Arc<dyn PhysicalExpr>>,
        input_data_type: DataType,
        within_group: Vec<(Arc<dyn PhysicalExpr>, bool, bool)>,
    ) -> Result<Self> {
        // Arguments should be [DesiredPercentileLiteral]
        debug_assert_eq!(expr.len(), 1);

        // Extract the desired percentile literal
        let lit = expr[0]
            .as_any()
            .downcast_ref::<Literal>()
            .ok_or_else(|| {
                DataFusionError::Internal(
                    "desired percentile argument must be float literal".to_string(),
                )
            })?
            .value();
        let percentile = match lit {
            ScalarValue::Float32(Some(q)) => *q as f64,
            ScalarValue::Float64(Some(q)) => *q,
            ScalarValue::Int8(Some(q)) => *q as f64,
            ScalarValue::Int16(Some(q)) => *q as f64,
            ScalarValue::Int32(Some(q)) => *q as f64,
            ScalarValue::Int64(Some(q)) => *q as f64,
            ScalarValue::UInt8(Some(q)) => *q as f64,
            ScalarValue::UInt16(Some(q)) => *q as f64,
            ScalarValue::UInt32(Some(q)) => *q as f64,
            ScalarValue::UInt64(Some(q)) => *q as f64,
            got => return Err(DataFusionError::NotImplemented(format!(
                "Percentile value for 'PERCENTILE_CONT' must be a numeric literal (got data type {})",
                got
            )))
        };

        // Ensure the percentile is between 0 and 1.
        if !(0.0..=1.0).contains(&percentile) {
            return Err(DataFusionError::Plan(format!(
                "Percentile value must be between 0.0 and 1.0 inclusive, {} is invalid",
                percentile
            )));
        }

        // Ensure that WITHIN GROUP contains exactly one value
        if within_group.len() != 1 {
            return Err(DataFusionError::Plan(
                "PERCENTILE_CONT ... WITHIN GROUP must have exactly one expression in ORDER BY".to_string(),
            ));
        }
        let (order_by, asc, _) = &within_group[0];

        // ORDER BY type must be Float64 or one of the Interval types
        match input_data_type {
            DataType::Float64 | DataType::Interval(_) => (),
            typ => {
                return Err(DataFusionError::Plan(format!(
                    "WITHIN GROUP (ORDER BY ...) must be Float64 or Interval, got {:?}",
                    typ
                )))
            }
        }

        Ok(Self {
            name: name.into(),
            input_data_type,
            percentile,
            // The physical expr to evaluate during accumulation
            expr: order_by.clone(),
            asc: *asc,
        })
    }
}

impl AggregateExpr for PercentileCont {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn field(&self) -> Result<Field> {
        Ok(Field::new(&self.name, self.input_data_type.clone(), true))
    }

    /// The state is the list of the non-NULL values seen so far.
    fn state_fields(&self) -> Result<Vec<Field>> {
        Ok(vec![Field::new(
            format_state_name(&self.name, "values"),
            DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
            false,
        )])
    }

    fn expressions(&self) -> Vec<Arc<dyn PhysicalExpr>> {
        vec![self.expr.clone()]
    }

    fn create_accumulator(&self) -> Result<Box<dyn Accumulator>> {
        if self.input_data_type != DataType::Float64 {
            return Err(DataFusionError::NotImplemented(format!(
                "percentile_cont(...) execution is not implemented for {}",
                self.input_data_type
            )));
        }

        Ok(Box::new(PercentileContAccumulator {
            percentile: self.percentile,
            asc: self.asc,
            values: vec![],
        }))
    }

    fn name(&self) -> &str {
        &self.name
    }
}

/// Exact `PERCENTILE_CONT` over Float64 values, with PostgreSQL semantics: NULLs are ignored,
/// the result interpolates linearly between the two nearest values, and an empty group gives
/// NULL.
#[derive(Debug)]
struct PercentileContAccumulator {
    percentile: f64,
    asc: bool,
    values: Vec<f64>,
}

impl Accumulator for PercentileContAccumulator {
    fn state(&self) -> Result<Vec<ScalarValue>> {
        let values = self
            .values
            .iter()
            .map(|v| ScalarValue::Float64(Some(*v)))
            .collect();
        Ok(vec![ScalarValue::List(
            Some(Box::new(values)),
            Box::new(DataType::Float64),
        )])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let array = values[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "percentile_cont expects Float64 input, got {}",
                    values[0].data_type()
                ))
            })?;
        self.values.extend(array.iter().flatten());
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let lists = states[0]
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "percentile_cont state must be a list, got {}",
                    states[0].data_type()
                ))
            })?;
        let values = lists
            .values()
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "percentile_cont state must be a list of Float64, got {}",
                    lists.data_type()
                ))
            })?;
        let offsets = lists.value_offsets();
        for i in (0..lists.len()).filter(|i| lists.is_valid(*i)) {
            let (start, end) = (offsets[i] as usize, offsets[i + 1] as usize);
            self.values.extend(
                (start..end)
                    .filter(|j| values.is_valid(*j))
                    .map(|j| values.value(j)),
            );
        }
        Ok(())
    }

    fn evaluate(&self) -> Result<ScalarValue> {
        if self.values.is_empty() {
            return Ok(ScalarValue::Float64(None));
        }

        // NaN sorts after every other value, as in PostgreSQL
        let mut values = self.values.clone();
        values.sort_unstable_by(|a, b| {
            a.partial_cmp(b)
                .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
        });
        if !self.asc {
            values.reverse();
        }

        let position = self.percentile * (values.len() - 1) as f64;
        let lower = position.floor() as usize;
        let upper = position.ceil() as usize;
        let value = if lower == upper {
            values[lower]
        } else {
            let fraction = position - lower as f64;
            values[lower] + (values[upper] - values[lower]) * fraction
        };
        Ok(ScalarValue::Float64(Some(value)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expressions::{col, lit};
    use arrow::datatypes::Schema;
    use arrow::record_batch::RecordBatch;

    fn percentile_cont(
        percentile: f64,
        asc: bool,
        schema: &Schema,
    ) -> Result<PercentileCont> {
        PercentileCont::new(
            "percentile_cont",
            vec![lit(ScalarValue::Float64(Some(percentile)))],
            DataType::Float64,
            vec![(col("v", schema)?, asc, false)],
        )
    }

    fn batch(values: Vec<Option<f64>>) -> Result<(RecordBatch, Schema)> {
        let schema = Schema::new(vec![Field::new("v", DataType::Float64, true)]);
        let array: ArrayRef = Arc::new(Float64Array::from(values));
        let batch = RecordBatch::try_new(Arc::new(schema.clone()), vec![array])?;
        Ok((batch, schema))
    }

    fn evaluate(agg: &PercentileCont, batch: &RecordBatch) -> Result<ScalarValue> {
        let mut accum = agg.create_accumulator()?;
        let values = agg.expressions()[0]
            .evaluate(batch)?
            .into_array(batch.num_rows());
        accum.update_batch(&[values])?;
        accum.evaluate()
    }

    #[test]
    fn percentile_cont_interpolates() -> Result<()> {
        let (batch, schema) =
            batch(vec![Some(4.0), None, Some(1.0), Some(2.0), Some(10.0)])?;
        let cases = [
            (0.0, true, 1.0),
            (0.25, true, 1.75),
            (0.5, true, 3.0),
            (1.0, true, 10.0),
            (0.25, false, 5.5),
            (1.0, false, 1.0),
        ];
        for (percentile, asc, expected) in cases {
            let agg = percentile_cont(percentile, asc, &schema)?;
            assert_eq!(
                evaluate(&agg, &batch)?,
                ScalarValue::Float64(Some(expected)),
                "percentile {} asc {}",
                percentile,
                asc
            );
        }
        Ok(())
    }

    #[test]
    fn percentile_cont_single_value() -> Result<()> {
        let (batch, schema) = batch(vec![Some(5.0)])?;
        let agg = percentile_cont(0.3, true, &schema)?;
        assert_eq!(evaluate(&agg, &batch)?, ScalarValue::Float64(Some(5.0)));
        Ok(())
    }

    #[test]
    fn percentile_cont_empty_and_all_nulls() -> Result<()> {
        for values in [vec![], vec![None, None]] {
            let (batch, schema) = batch(values)?;
            let agg = percentile_cont(0.5, true, &schema)?;
            assert_eq!(evaluate(&agg, &batch)?, ScalarValue::Float64(None));
        }
        Ok(())
    }

    #[test]
    fn percentile_cont_merges_partial_states() -> Result<()> {
        let (batch1, schema) = batch(vec![Some(10.0), None, Some(1.0)])?;
        let (batch2, _) = batch(vec![Some(4.0), Some(2.0)])?;
        let empty_state = ScalarValue::List(None, Box::new(DataType::Float64));
        let agg = percentile_cont(0.5, true, &schema)?;

        let mut partial1 = agg.create_accumulator()?;
        let mut partial2 = agg.create_accumulator()?;
        partial1
            .update_batch(&[agg.expressions()[0].evaluate(&batch1)?.into_array(3)])?;
        partial2
            .update_batch(&[agg.expressions()[0].evaluate(&batch2)?.into_array(2)])?;

        let states = ScalarValue::iter_to_array(vec![
            partial1.state()?.remove(0),
            empty_state,
            partial2.state()?.remove(0),
        ])?;
        let mut last = agg.create_accumulator()?;
        last.merge_batch(&[states])?;
        assert_eq!(last.evaluate()?, ScalarValue::Float64(Some(3.0)));
        Ok(())
    }

    #[test]
    fn percentile_cont_sorts_nan_last() -> Result<()> {
        let (batch, schema) = batch(vec![Some(f64::NAN), Some(1.0), Some(2.0)])?;
        let agg = percentile_cont(0.5, true, &schema)?;
        assert_eq!(evaluate(&agg, &batch)?, ScalarValue::Float64(Some(2.0)));
        let agg = percentile_cont(0.5, false, &schema)?;
        assert_eq!(evaluate(&agg, &batch)?, ScalarValue::Float64(Some(2.0)));
        let agg = percentile_cont(0.0, true, &schema)?;
        assert_eq!(evaluate(&agg, &batch)?, ScalarValue::Float64(Some(1.0)));
        Ok(())
    }

    #[test]
    fn percentile_cont_integer_percentile() -> Result<()> {
        let (batch, schema) = batch(vec![Some(1.0), Some(3.0)])?;
        let agg = PercentileCont::new(
            "percentile_cont",
            vec![lit(ScalarValue::Int64(Some(1)))],
            DataType::Float64,
            vec![(col("v", &schema)?, true, false)],
        )?;
        assert_eq!(evaluate(&agg, &batch)?, ScalarValue::Float64(Some(3.0)));
        Ok(())
    }

    #[test]
    fn percentile_cont_result_is_nullable() -> Result<()> {
        let (_, schema) = batch(vec![])?;
        assert!(percentile_cont(0.5, true, &schema)?.field()?.is_nullable());
        Ok(())
    }
}
