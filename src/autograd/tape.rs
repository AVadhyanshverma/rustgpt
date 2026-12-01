use std::collections::HashMap;

use crate::autograd::tensor::Tensor;
use crate::backend::{Backend, Buffer};
use crate::error::Result;

type BackwardFn = Box<dyn FnOnce(&Buffer, &mut TapeGrads) -> Result<()>>;

pub struct TapeGrads<'a> {
    backend: &'a Backend,
    grads: &'a mut HashMap<usize, Buffer>,
}

impl<'a> TapeGrads<'a> {
    pub fn accumulate(&mut self, tensor: &Tensor, grad_contrib: Buffer) -> Result<()> {
        if !tensor.requires_grad() {
            return Ok(());
        }
        if tensor.is_leaf() {
            let mut slot = tensor.grad_mut();
            match slot.as_mut() {
                Some(existing) => self.backend.add_inplace(existing, &grad_contrib)?,
                None => *slot = Some(grad_contrib),
            }
        } else {
            let id = tensor.id();
            match self.grads.get_mut(&id) {
                Some(existing) => self.backend.add_inplace(existing, &grad_contrib)?,
                None => {
                    self.grads.insert(id, grad_contrib);
                }
            }
        }
        Ok(())
    }
}

struct Node {
    output_id: usize,
    backward: BackwardFn,
}

/// Explicit reverse-mode autograd tape.
/// Releases intermediate activation buffers immediately during `backward()`.
pub struct Tape {
    nodes: Vec<Node>,
}

impl Default for Tape {
    fn default() -> Self {
        Self::new()
    }
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn push(&mut self, output: &Tensor, backward: BackwardFn) {
        self.nodes.push(Node {
            output_id: output.id(),
            backward,
        });
    }

    /// Runs reverse-mode autodiff starting from `(root_tensor, root_grad)`.
    pub fn backward(mut self, root: &Tensor, root_grad: Buffer) -> Result<()> {
        let backend = root.backend();
        let mut grad_map: HashMap<usize, Buffer> = HashMap::new();
        if root.is_leaf() {
            let mut slot = root.grad_mut();
            match slot.as_mut() {
                Some(existing) => backend.add_inplace(existing, &root_grad)?,
                None => *slot = Some(root_grad),
            }
            return Ok(());
        }
        grad_map.insert(root.id(), root_grad);

        for node in self.nodes.drain(..).rev() {
            if let Some(d_out) = grad_map.remove(&node.output_id) {
                let mut ctx = TapeGrads {
                    backend,
                    grads: &mut grad_map,
                };
                (node.backward)(&d_out, &mut ctx)?;
            }
        }
        Ok(())
    }
}
