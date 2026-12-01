use std::cell::{Ref, RefCell, RefMut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::backend::{Backend, Buffer};
use crate::error::{Error, Result};

static NEXT_TENSOR_ID: AtomicUsize = AtomicUsize::new(1);

fn next_id() -> usize {
    NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed)
}

pub struct TensorInner {
    pub id: usize,
    pub shape: Vec<usize>,
    pub data: RefCell<Buffer>,
    pub grad: RefCell<Option<Buffer>>,
    pub requires_grad: bool,
    pub is_leaf: bool,
    pub weight_decay: bool,
    pub backend: Backend,
}

#[derive(Clone)]
pub struct Tensor(pub Arc<TensorInner>);

impl Tensor {
    pub fn from_vec(
        backend: &Backend,
        data: &[f32],
        shape: Vec<usize>,
        requires_grad: bool,
    ) -> Result<Self> {
        let numel: usize = shape.iter().product();
        if numel != data.len() {
            return Err(Error::Shape(format!(
                "shape {shape:?} expects {numel} elements, got {}",
                data.len()
            )));
        }
        let buf = backend.from_f32(data)?;
        Ok(Self(Arc::new(TensorInner {
            id: next_id(),
            shape,
            data: RefCell::new(buf),
            grad: RefCell::new(None),
            requires_grad,
            is_leaf: requires_grad,
            weight_decay: false,
            backend: backend.clone(),
        })))
    }

    pub fn zeros(backend: &Backend, shape: Vec<usize>, requires_grad: bool) -> Result<Self> {
        let numel: usize = shape.iter().product();
        let buf = backend.alloc_zeros(numel)?;
        Ok(Self(Arc::new(TensorInner {
            id: next_id(),
            shape,
            data: RefCell::new(buf),
            grad: RefCell::new(None),
            requires_grad,
            is_leaf: requires_grad,
            weight_decay: false,
            backend: backend.clone(),
        })))
    }

    pub fn from_buffer(
        backend: &Backend,
        buf: Buffer,
        shape: Vec<usize>,
        requires_grad: bool,
        is_leaf: bool,
    ) -> Self {
        Self(Arc::new(TensorInner {
            id: next_id(),
            shape,
            data: RefCell::new(buf),
            grad: RefCell::new(None),
            requires_grad,
            is_leaf,
            weight_decay: false,
            backend: backend.clone(),
        }))
    }

    pub fn parameter(
        backend: &Backend,
        data: &[f32],
        shape: Vec<usize>,
        weight_decay: bool,
    ) -> Result<Self> {
        let numel: usize = shape.iter().product();
        if numel != data.len() {
            return Err(Error::Shape(format!(
                "param shape {shape:?} expects {numel} elements, got {}",
                data.len()
            )));
        }
        let buf = backend.from_f32(data)?;
        Ok(Self(Arc::new(TensorInner {
            id: next_id(),
            shape,
            data: RefCell::new(buf),
            grad: RefCell::new(None),
            requires_grad: true,
            is_leaf: true,
            weight_decay,
            backend: backend.clone(),
        })))
    }

    #[inline]
    pub fn id(&self) -> usize {
        self.0.id
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.0.shape
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.0.shape.iter().product()
    }

    #[inline]
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.0.is_leaf
    }

    #[inline]
    pub fn weight_decay(&self) -> bool {
        self.0.weight_decay
    }

    #[inline]
    pub fn backend(&self) -> &Backend {
        &self.0.backend
    }

    pub fn data(&self) -> Ref<'_, Buffer> {
        self.0.data.borrow()
    }

    pub fn data_mut(&self) -> RefMut<'_, Buffer> {
        self.0.data.borrow_mut()
    }

    pub fn grad(&self) -> Ref<'_, Option<Buffer>> {
        self.0.grad.borrow()
    }

    pub fn grad_mut(&self) -> RefMut<'_, Option<Buffer>> {
        self.0.grad.borrow_mut()
    }

    pub fn zero_grad(&self) -> Result<()> {
        let mut g = self.0.grad.borrow_mut();
        if let Some(buf) = g.as_mut() {
            self.0.backend.zero_buf(buf)?;
        }
        Ok(())
    }

    pub fn to_vec(&self) -> Result<Vec<f32>> {
        self.0.backend.to_vec(&self.0.data.borrow())
    }

    pub fn grad_to_vec(&self) -> Result<Option<Vec<f32>>> {
        let g = self.0.grad.borrow();
        match g.as_ref() {
            Some(buf) => Ok(Some(self.0.backend.to_vec(buf)?)),
            None => Ok(None),
        }
    }
}
