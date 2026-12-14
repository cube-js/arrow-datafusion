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

use crate::Result;
use crate::{DFSchemaRef, DataFusionError, ScalarValue};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

pub struct OuterQueryCursor {
    schema: SchemaRef,
    /// Schema of the outer rows, with qualifiers, to find an outer column by index
    input_schema: Option<DFSchemaRef>,
    record_batch_and_pos: std::sync::RwLock<Option<(Arc<RecordBatch>, usize)>>,
}

impl Debug for OuterQueryCursor {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("OuterQueryCursor").finish()
    }
}

impl OuterQueryCursor {
    pub fn new(schema: SchemaRef) -> Self {
        Self {
            schema,
            input_schema: None,
            record_batch_and_pos: std::sync::RwLock::new(None),
        }
    }

    /// Sets the schema of the outer rows, so that an outer column can be found by
    /// its qualified name rather than by its name alone
    pub fn with_input_schema(mut self, input_schema: DFSchemaRef) -> Self {
        self.input_schema = Some(input_schema);
        self
    }

    pub fn input_schema(&self) -> Option<&DFSchemaRef> {
        self.input_schema.as_ref()
    }

    pub fn set_batch(&self, record_batch: Arc<RecordBatch>) -> Result<()> {
        let mut option = self
            .record_batch_and_pos
            .write()
            .map_err(|e| DataFusionError::Execution(e.to_string()))?;
        *option = Some((record_batch, 0));
        Ok(())
    }

    pub fn set_position(&self, pos: usize) -> Result<()> {
        if let Some(batch_and_pos) = self
            .record_batch_and_pos
            .write()
            .map_err(|e| DataFusionError::Execution(e.to_string()))?
            .as_mut()
        {
            batch_and_pos.1 = pos;
            Ok(())
        } else {
            Err(DataFusionError::Execution(
                "Trying to set position on uninitialized OuterQueryCursor".to_string(),
            ))
        }
    }

    pub fn field_value_at(&self, index: usize) -> Result<ScalarValue> {
        self.with_current_row(|batch, pos| {
            if index >= batch.num_columns() {
                return Err(DataFusionError::Execution(format!(
                    "Outer query column {} is out of bounds for {} columns",
                    index,
                    batch.num_columns()
                )));
            }
            ScalarValue::try_from_array(batch.column(index), pos)
        })
    }

    pub fn field_value(&self, name: &str) -> Result<ScalarValue> {
        self.with_current_row(|batch, pos| {
            let col_index = batch.schema().index_of(name)?;
            ScalarValue::try_from_array(batch.column(col_index), pos)
        })
    }

    fn with_current_row<T>(
        &self,
        f: impl FnOnce(&RecordBatch, usize) -> Result<T>,
    ) -> Result<T> {
        let guard = self
            .record_batch_and_pos
            .read()
            .map_err(|e| DataFusionError::Execution(e.to_string()))?;
        let (batch, pos) = guard.as_ref().ok_or_else(|| {
            DataFusionError::Execution(
                "Trying to read a column of an uninitialized OuterQueryCursor"
                    .to_string(),
            )
        })?;
        f(batch, *pos)
    }

    pub fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}
