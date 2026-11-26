First network i did had layer sizes (28 * 28), 300, 200, 100, 10 chosen quite arbitrarily after just testing around. I did 100 rounds of testing where each round were 50 traning data with backpropegation.

it seems to get about 50% - 60% of of the testing datas numbers correctly


then i added convolution and changed network to 625, 200, 100, 10 layer sizes. Finnaly i increesed training to 200 in batch size and 30000 rounds. This resulted in a final 85% of gusses bein right in testing data.