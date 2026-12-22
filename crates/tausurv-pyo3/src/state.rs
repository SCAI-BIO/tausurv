//! Byte encoding of fitted models, used for pickling.
//!
//! One format-version byte followed by the postcard encoding of the model.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Serialize;
use serde::de::DeserializeOwned;

/// Postcard stores neither field names nor types, so any change to the fields
/// of `Tree`, `Forest` or `StepFunction` needs a new version here. Without it,
/// old pickles would decode into wrong values instead of failing.
const FORMAT_VERSION: u8 = 1;

pub fn encode<M: Serialize>(model: &M) -> PyResult<Vec<u8>> {
    postcard::to_extend(model, vec![FORMAT_VERSION])
        .map_err(|e| PyValueError::new_err(format!("cannot encode the fitted model: {e}")))
}

pub fn decode<M: DeserializeOwned>(state: &[u8]) -> PyResult<M> {
    let (&version, body) = state
        .split_first()
        .ok_or_else(|| PyValueError::new_err("fitted model state is empty"))?;
    if version != FORMAT_VERSION {
        return Err(PyValueError::new_err(format!(
            "fitted model state has format version {version}, but this version of \
             tausurv reads version {FORMAT_VERSION}; refit the model or load it with \
             the tausurv version that saved it"
        )));
    }
    postcard::from_bytes(body)
        .map_err(|e| PyValueError::new_err(format!("fitted model state is corrupted: {e}")))
}
