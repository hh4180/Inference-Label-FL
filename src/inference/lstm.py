import torch
import torch.nn as nn
from torch.nn.functional import softmax
import torch.nn.functional as F


class LSTM(nn.Module):
    def __init__(self, embedding_length, hidden_size, output_size, batch_size):
        super(LSTM, self).__init__()
        self.embedding_length = embedding_length
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.batch_size = batch_size
        self.lstm = nn.LSTM(self.embedding_length, self.hidden_size, batch_first=True, bidirectional=True)
        self.FC = nn.Linear(self.hidden_size*2, self.output_size)

    def attention_net(self, lstm_output, final_state):
        # lstm_output : [batch_size, n_step, n_hidden * num_directions(=2)], F matrix
        # final_state : [num_layers(=1) * num_directions(=2), batch_size, n_hidden]

        batch_size = len(lstm_output)
        # hidden = final_state.view(batch_size,-1,1)
        hidden = torch.cat((final_state[0], final_state[1]), dim=1).unsqueeze(2)
        # hidden : [batch_size, n_hidden * num_directions(=2), n_layer(=1)]
        attn_weights = torch.bmm(lstm_output, hidden).squeeze(2)
        # attn_weights : [batch_size,n_step]
        soft_attn_weights = F.softmax(attn_weights, 1)

        # context: [batch_size, n_hidden * num_directions(=2)]
        context = torch.bmm(lstm_output.transpose(1, 2), soft_attn_weights.unsqueeze(2)).squeeze(2)

        return context, soft_attn_weights

    def forward(self, x):
        # h_0 = Variable(torch.zeros(2, len(x), self.hidden_size).cuda())
        #
        # c_0 = Variable(torch.zeros(2, len(x), self.hidden_size).cuda())
        #
        #

        output, (final_hidden_state, final_cell_state) = self.lstm(x)

        # output, (final_hidden_state, final_cell_state) = self.lstm(x, (h_0, c_0))
        # output = self.label(output[:, -1, :])
        # tmp = output[:, -1, :]

        output, attention = self.attention_net(output, final_hidden_state)
        output = self.FC(output)

        # output = self.FC(final_hidden_state[-1])

        return softmax(output, 1)