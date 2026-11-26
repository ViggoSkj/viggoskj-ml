use core::net;
use ndarray::{concatenate, prelude::*};
use ndarray_rand::{
    RandomExt, rand,
    rand_distr::{Uniform, num_traits::Pow},
};
use std::{
    iter::Peekable,
    ops::{Add, Mul},
    os::raw,
};

#[derive(Clone)]
struct Layer {
    matrix: ndarray::Array2<f32>,
    next: Option<Box<Layer>>,
}

#[derive(Clone)]
pub struct NeuralNetwork {
    input_layer: Layer,
}

impl NeuralNetwork {
    pub fn new(layers: Vec<usize>) -> NeuralNetwork {
        let mut iter = layers.into_iter().rev().peekable();
        let mut layer = None;

        while let Some(layer_size) = iter.next() {
            if let Some(input_size) = iter.peek() {
                let mut new_layer = Layer::new(*input_size, layer_size);
                if let Some(some_layer) = layer {
                    new_layer.next = Some(Box::new(some_layer));
                }
                layer = Some(new_layer);
            } else {
                break;
            }
        }

        NeuralNetwork {
            input_layer: layer.unwrap(),
        }
    }

    pub fn evaluate(self: &mut NeuralNetwork, input: ndarray::Array1<f32>) -> ndarray::Array1<f32> {
        self.input_layer.evaluate(input)
    }

    pub fn error(
        self: &mut NeuralNetwork,
        input: ndarray::Array1<f32>,
        expected: ndarray::Array1<f32>,
    ) -> f32 {
        let result = self.evaluate(input);

        result
            .iter()
            .zip(expected.iter())
            .map(|(res, exp)| (res - exp).powi(2))
            .sum::<f32>()
            / expected.len() as f32
    }

    pub fn back_propogate(
        self: &mut NeuralNetwork,
        record: &mut NeuralNetwork,
        error: &mut f32,
        target: ndarray::Array1<f32>,
        input: ndarray::Array1<f32>,
    ) {
        self.input_layer
            .back_propogate(error, &mut record.input_layer, target, input);
    }

    pub fn apply(self: &mut NeuralNetwork, network: &NeuralNetwork, factor: f32) {
        self.input_layer.apply(&network.input_layer, factor);
    }

    pub fn print(self: &NeuralNetwork) {
        self.input_layer.print();
    }
}

impl Layer {
    fn new(input_size: usize, output_size: usize) -> Layer {
        let matrix: ndarray::Array2<f32> = ndarray::Array2::<f32>::random(
            (output_size, input_size + 1),
            Uniform::new(-1.0, 1.0).unwrap(),
        );
        Layer { matrix, next: None }
    }

    fn evaluate(self: &mut Layer, input: ndarray::Array1<f32>) -> ndarray::Array1<f32> {
        let extended = concatenate![ndarray::Axis(0), input.view(), ndarray::arr1(&[1.0]).view()];
        let mut res: ndarray::Array1<f32> = activate(&self.matrix.dot(&extended));
        if let Some(next) = self.next.as_mut() {
            res = next.evaluate(res);
        }
        res
    }

    pub fn back_propogate(
        self: &Layer,
        error: &mut f32,
        record_sibling: &mut Layer,
        target: ndarray::Array1<f32>,
        input: ndarray::Array1<f32>,
    ) -> ndarray::Array1<f32> {
        let extended;

        extended = concatenate![ndarray::Axis(0), input.view(), ndarray::arr1(&[1.0]).view()];

        let raw_inputs: ndarray::Array1<f32> = self.matrix.dot(&extended);
        let output: ndarray::Array1<f32> = activate(&raw_inputs);
        if let Some(next) = self.next.as_deref() {
            let next_sibling = record_sibling.next.as_deref_mut().unwrap();

            // get next layer nodes dirivitives
            let out_derivs: ndarray::Array1<f32> =
                next.back_propogate(error, next_sibling, target, output);

            return self.back(
                record_sibling,
                out_derivs.view(),
                raw_inputs.view(),
                extended.view(),
            );
        } else {
            let out_derivs = ndarray::Array1::from_iter(
                target
                    .iter()
                    .zip(output.clone())
                    .map(|(exp, out)| 2. * (out - exp)),
            );
            *error = target
                .iter()
                .zip(output)
                .map(|(exp, out)| (out - exp).pow(2))
                .sum();
            *error /= out_derivs.len() as f32;
            return self.back(
                record_sibling,
                out_derivs.view(),
                raw_inputs.view(),
                extended.view(),
            );
        }
    }

    fn back(
        self: &Layer,
        record_sibling: &mut Layer,
        next_layer_node_derivs: ndarray::ArrayView1<f32>,
        weighted_inputs: ndarray::ArrayView1<f32>,
        inputs: ndarray::ArrayView1<f32>,
    ) -> ndarray::Array1<f32> {
        let mut next_out_derivs = ndarray::Array1::zeros(self.matrix.len_of(Axis(1)) - 1);
        for node_index in 0..self.matrix.len_of(Axis(0)) {
            // loop though all hte nodes weights

            let raw_input = weighted_inputs[node_index];

            // weights
            for (input_node_index, w) in self.weight_view(node_index).iter().enumerate() {
                next_out_derivs[input_node_index] +=
                    *w * activate_func_deriv(raw_input) * next_layer_node_derivs[node_index];

                record_sibling.matrix[[node_index, input_node_index]] = inputs[input_node_index]
                    * activate_func_deriv(raw_input)
                    * next_layer_node_derivs[node_index];
            }

            let bias_col = self.matrix.len_of(Axis(1));

            // bias
            for node_index in 0..self.matrix.len_of(Axis(0)) {
                record_sibling.matrix[[node_index, bias_col - 1]] =
                    activate_func_deriv(raw_input) * next_layer_node_derivs[node_index];
            }
        }
        next_out_derivs
    }

    pub fn apply(self: &mut Layer, apply_layer: &Layer, factor: f32) {
        if let Some(next) = self.next.as_mut() {
            next.apply(apply_layer.next.as_deref().unwrap(), factor);
        }
        self.matrix += &(&apply_layer.matrix * factor);
    }

    fn weight_view(self: &Layer, node_index: usize) -> ArrayView1<f32> {
        self.matrix.slice(s![node_index, ..-1])
    }

    pub fn print(self: &Layer) {
        println!("{}", self.matrix);
        if let Some(next) = self.next.as_ref() {
            next.print();
        }
    }
}

fn activate(input: &ndarray::Array1<f32>) -> ndarray::Array1<f32> {
    input.map(|v| activate_func(*v))
}

fn activate_func(val: f32) -> f32 {
    return 1. / (1. + (-val).exp());
}

fn activate_func_deriv(val: f32) -> f32 {
    return activate_func(val) * (1. - activate_func(val));
}
