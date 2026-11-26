mod nn;
use crate::nn::*;
use mnist::*;
use ndarray::{ViewRepr, prelude::*};
use ndarray_conv::{ConvExt, ConvFFTExt};

fn main() {
    // Deconstruct the returned Mnist struct.
    let Mnist {
        trn_img,
        trn_lbl,
        tst_img,
        tst_lbl,
        ..
    } = MnistBuilder::new()
        .label_format_digit()
        .training_set_length(50_000)
        .validation_set_length(10_000)
        .test_set_length(10_000)
        .finalize();

    let mut image_num = 0;

    // Can use an Array2 or Array3 here (Array3 for visualization)
    let train_data = Array3::from_shape_vec((50_000, 28, 28), trn_img)
        .expect("Error converting images to Array3 struct")
        .map(|x| *x as f32 / 256.0);

    let t: ArrayBase<ViewRepr<&f32>, Dim<[usize; 3]>, f32> =
        train_data.slice(s![image_num..2, .., ..]);

    // Convert the returned Mnist struct to Array2 format
    let train_labels: Array2<f32> = Array2::from_shape_vec((50_000, 1), trn_lbl)
        .expect("Error converting training labels to Array2 struct")
        .map(|x| *x as f32);

    let t2 = train_labels.slice(s![image_num, ..]);

    let _test_data = Array3::from_shape_vec((10_000, 28, 28), tst_img)
        .expect("Error converting images to Array3 struct")
        .map(|x| *x as f32 / 256.);

    let _test_labels: Array2<f32> = Array2::from_shape_vec((10_000, 1), tst_lbl)
        .expect("Error converting testing labels to Array2 struct")
        .map(|x| *x as f32);

    let test_size = 200;
    let mut factor = -0.01;

    let mut network = NeuralNetwork::new(vec![625, 200, 100, 10]);

    //test(&mut network, _test_data.view(), _test_labels.view());

    let mut err = 1.;
    for i in 0..30000 {
        err = backwards(
            &mut network,
            train_data.slice(s![image_num..(image_num + test_size), .., ..]),
            train_labels.slice(s![image_num..(image_num + test_size), ..]),
            factor,
        );
        println!("avg_err {}", err);

        factor = -0.5 * err;
        image_num += test_size;
        image_num = image_num%9000;
    }
    test(&mut network, _test_data.view(), _test_labels.view());

    /*

       for i in 0..100 {
           let mut new_net = network.clone();
           new_net.mutate(factor);
           let new_ref: f32 = test_preformance(
               &mut new_net,
               train_data.slice(s![image_num..(image_num + 1 + test_size), .., ..]),
               train_labels.slice(s![image_num..(image_num + 1 + test_size), ..]),
           );

           println!("{}     {}", pref, new_ref);
           if new_ref < pref {
               pref = new_ref;
               network = new_net;
               image_num = random_range(0..2000);
           }
       }
       test(
           &mut network,
           train_data.slice(s![image_num..(image_num + 1 + test_size), .., ..]),
           train_labels.slice(s![image_num..(image_num + 1 + test_size), ..]),
       );
    */

    /*
        let mut network = NeuralNetwork::new(vec![2, 3, 2]);

    for i in 0..10 {
        let mut net = network.back_propogate(
            ndarray::Array1::from_vec(vec![1.0, 0.0]),
            ndarray::Array1::from_vec(vec![0.0, 1.0]),
        );
        network.apply(&mut net, -factor);
        let err = network.error(
            ndarray::Array1::from_vec(vec![0.0, 1.0]),
            ndarray::Array1::from_vec(vec![1.0, 0.0]),
        );
        println!("err: {}", err);
    }
    */
}

fn backwards(
    network: &mut NeuralNetwork,
    training_data: ArrayBase<ViewRepr<&f32>, Dim<[usize; 3]>, f32>,
    training_labels: ArrayBase<ViewRepr<&f32>, Dim<[usize; 2]>, f32>,
    factor: f32,
) -> f32 {
    let count = training_labels.len() as f32;
    let mut deriv_net: Option<NeuralNetwork> = None;
    let mut avg_err = 0.;

    let mut temp_deriv = network.clone();

    for p in training_data
        .axis_iter(Axis(0))
        .zip(training_labels.axis_iter(Axis(0)))
    {
        let mut err = 0.;
        network.back_propogate(
            &mut temp_deriv,
            &mut err,
            to_target(*p.1.first().unwrap()),
            to_input(p.0),
        );

        avg_err += err / count;

        if let Some(curr) = &mut deriv_net {
            curr.apply(&temp_deriv, 1.0 / count);
        } else {
            deriv_net = Some(temp_deriv.clone());
        }
    }

    network.apply(&mut deriv_net.unwrap(), factor);
    avg_err
}

fn test(
    network: &mut NeuralNetwork,
    training_data: ArrayBase<ViewRepr<&f32>, Dim<[usize; 3]>, f32>,
    training_labels: ArrayBase<ViewRepr<&f32>, Dim<[usize; 2]>, f32>,
) {
    let mut wrong = 0;
    let mut correct = 0;
    for p in training_data
        .axis_iter(Axis(0))
        .zip(training_labels.axis_iter(Axis(0)))
    {
        let mut res = network.evaluate(to_input(p.0));
        let mut chos = chosen(&res);
        if *p.1.first().unwrap() == (chos as f32) {
            correct += 1;
        } else {
            wrong += 1;
        }
    }

    println!(
        "{} correct out of {} ({})",
        correct,
        correct + wrong,
        correct as f32 / (correct + wrong) as f32
    );
}

fn to_target(training_label: f32) -> ndarray::Array1<f32> {
    ndarray::Array1::from_vec(match training_label {
        0. => vec![1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
        1. => vec![0., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
        2. => vec![0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],
        3. => vec![0., 0., 0., 1., 0., 0., 0., 0., 0., 0.],
        4. => vec![0., 0., 0., 0., 1., 0., 0., 0., 0., 0.],
        5. => vec![0., 0., 0., 0., 0., 1., 0., 0., 0., 0.],
        6. => vec![0., 0., 0., 0., 0., 0., 1., 0., 0., 0.],
        7. => vec![0., 0., 0., 0., 0., 0., 0., 1., 0., 0.],
        8. => vec![0., 0., 0., 0., 0., 0., 0., 0., 1., 0.],
        9. => vec![0., 0., 0., 0., 0., 0., 0., 0., 0., 1.],
        _ => panic!("!A"),
    })
}

fn to_input(data: ArrayBase<ViewRepr<&f32>, Dim<[usize; 2]>, f32>) -> ndarray::Array1<f32> {
    convolute(data)
}

fn chosen(out: &ndarray::Array1<f32>) -> i32 {
    let mut max = -1000.0;
    let mut max_i = 0;
    let mut i = 0;
    for v in out {
        if *v > max {
            max_i = i;
            max = *v;
        }
        i += 1;
    }

    max_i
}

fn convolute(img: ndarray::ArrayView2<f32>) -> ndarray::Array1<f32> {
    let kernel = array![[1., 1., 1., 1.], [0., 0., 0.,0.], [0., 0., 0.,0.], [-1., -1., -1.,-1.]];

    let conv = img.conv_fft(
        &kernel,
        ndarray_conv::ConvMode::Valid,
        ndarray_conv::PaddingMode::Zeros,
    )
    .unwrap()
    .view()
    .to_owned();
    let len = conv.len();
    conv.into_shape_with_order(len)
    .unwrap()
}
