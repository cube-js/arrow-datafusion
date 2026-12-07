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

/// Enum used for differenciating population and sample for statistical functions
#[derive(Debug, Clone, Copy)]
pub enum StatsType {
    /// Population
    Population,
    /// Sample
    Sample,
}

/// Mean of two merged groups. The delta form keeps equal means exact, so that a constant
/// column keeps a zero variance after any number of merges.
pub(crate) fn merge_mean(mean1: f64, count1: u64, mean2: f64, count2: u64) -> f64 {
    mean1 + (mean2 - mean1) * (count2 as f64 / (count1 + count2) as f64)
}
