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

//! Column expression

use std::sync::Arc;

use arrow::{
    datatypes::{DataType, Schema},
    record_batch::RecordBatch,
};

use crate::PhysicalExpr;
use datafusion_common::OuterQueryCursor;
use datafusion_common::Result;
use datafusion_expr::ColumnarValue;

/// Represents the column at a given index in a RecordBatch
#[derive(Debug, Clone)]
pub struct OuterColumn {
    name: String,
    /// Index in the outer rows, when the column was found by its qualified name
    index: Option<usize>,
    outer_query_cursor: Arc<OuterQueryCursor>,
}

impl OuterColumn {
    /// Create a new column expression
    pub fn new(name: &str, outer_query_cursor: Arc<OuterQueryCursor>) -> Self {
        Self {
            name: name.to_owned(),
            index: None,
            outer_query_cursor,
        }
    }

    /// Create a column expression that reads the outer row at `index`
    pub fn new_with_index(
        name: &str,
        index: usize,
        outer_query_cursor: Arc<OuterQueryCursor>,
    ) -> Self {
        Self {
            name: name.to_owned(),
            index: Some(index),
            outer_query_cursor,
        }
    }

    fn field(&self) -> Result<arrow::datatypes::Field> {
        match (self.index, self.outer_query_cursor.input_schema()) {
            (Some(index), Some(input_schema)) => {
                Ok(input_schema.field(index).field().clone())
            }
            _ => Ok(self
                .outer_query_cursor
                .schema()
                .field_with_name(self.name.as_str())?
                .clone()),
        }
    }
}

impl std::fmt::Display for OuterColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}

impl PhysicalExpr for OuterColumn {
    /// Return a reference to Any that can be used for downcasting
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    /// Get the data type of this expression, given the schema of the input
    fn data_type(&self, _: &Schema) -> Result<DataType> {
        Ok(self.field()?.data_type().clone())
    }

    /// Decide whehter this expression is nullable, given the schema of the input
    fn nullable(&self, _: &Schema) -> Result<bool> {
        Ok(self.field()?.is_nullable())
    }

    /// Evaluate the expression
    fn evaluate(&self, _: &RecordBatch) -> Result<ColumnarValue> {
        Ok(ColumnarValue::Scalar(match self.index {
            Some(index) => self.outer_query_cursor.field_value_at(index)?,
            None => self.outer_query_cursor.field_value(self.name.as_str())?,
        }))
    }
}
