import copy
import torch
from torch import optim

def FedAvg(lora_locals, logger):
    """_summary_

    Args:
        lora_locals (list[dict[dcit[list[tensor]]]]): clients, layer_index, lora_ft_part, [lora_A, lora_B]
        logger (_type_): _description_

    Returns:
        lora_avg dict[dcit[list[tensor]]]: layer_index, lora_ft_part, [lora_A, lora_B]
        layer_lora_ft_part_r_list dict[dict[int]]: layer_index, lora_ft_part, r
        layer_lora_ft_part_w_list dict[dict[tensor]]: layer_index, lora_ft_part, W
    """
    
    lora_avg = copy.deepcopy(lora_locals[0])

    for i in range(1, len(lora_locals)):   
        for layer_index in lora_locals[i]:
            for lora_ft_part in lora_locals[i][layer_index]:
                length = len(lora_locals[i][layer_index][lora_ft_part])
                for index in range(length):
                    lora_avg[layer_index][lora_ft_part][index] = torch.add(
                        lora_avg[layer_index][lora_ft_part][index], 
                        lora_locals[i][layer_index][lora_ft_part][index]
                    )

    for layer_index in lora_avg:
        for lora_ft_part in lora_avg[layer_index]:
            length = len(lora_avg[layer_index][lora_ft_part])
            for index in range(length):
                lora_avg[layer_index][lora_ft_part][index] = torch.div(
                    lora_avg[layer_index][lora_ft_part][index],
                    len(lora_locals)
                )

    layer_lora_ft_part_w_list = {} 
    layer_lora_ft_part_r_list = {} 
    for layer in lora_avg:
        lora_ft_parts_w = {}
        lora_ft_parts_r = {}
        for lora_ft_part in lora_avg[layer]:
            lora_ft_parts_w[lora_ft_part] = lora_avg[layer][lora_ft_part][1] @ lora_avg[layer][lora_ft_part][0]
            lora_ft_parts_r[lora_ft_part] = lora_avg[layer][lora_ft_part][0].shape[0]
        layer_lora_ft_part_w_list[layer] = lora_ft_parts_w
        layer_lora_ft_part_r_list[layer] = lora_ft_parts_r
    
    return lora_avg, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list

def FWSVD(W, previous_W, r: int, adaptive:bool, threshold:float, logger):
    delta_W = W - previous_W
    
    IW = torch.pow(delta_W, 2) 
    IW = torch.sum(IW, dim=1) 
    IW = torch.diag(torch.sqrt(IW)) 

    U, S, Vh = torch.linalg.svd(IW @ W, full_matrices=False)
    logger.debug(f"singular values: {S.tolist()[:20]}")
    
    if adaptive:
        
        squared_singular_values = S.pow(2)
        
        total_squared_sum = torch.sum(squared_singular_values)
        
        cumulative_squared_sum = torch.cumsum(squared_singular_values, dim=0)
        
        threshold = threshold * total_squared_sum
        
        index = torch.where(cumulative_squared_sum >= threshold)[0][0]
        r = index.item() + 1

    B = torch.inverse(IW) @ U[:, :r] @ torch.diag(S[:r])
    A = Vh[:r, :]
    
    W_approx = torch.mm(B, A)
    loss = torch.norm(W - W_approx) / W.numel()

    return A, B, loss, r

def aggregate(lora):
    layer_lora_ft_part_list = [] 

    device = lora[0][0][0][0].device
    for layer in lora[0]: 
        
        lora_ft_part_list = []
        for lora_ft_part in layer: 
            
            lora_ft_part_shape = torch.Size((lora_ft_part[1].shape[0], lora_ft_part[0].shape[1]))
            lora_ft_part_dtype = lora_ft_part[0].dtype
            lora_ft_part_list.append(torch.zeros(lora_ft_part_shape, dtype=lora_ft_part_dtype, device=device))
        layer_lora_ft_part_list.append(lora_ft_part_list)

    for client in lora: 
        for layer_index, layer in enumerate(client): 
            for lora_ft_part_index, lora_ft_part in enumerate(layer): 
                
                layer_lora_ft_part_list[layer_index][lora_ft_part_index] += torch.mm(lora_ft_part[1], lora_ft_part[0])

    client_numer = len(lora)
    for layer in layer_lora_ft_part_list: 
        for lora_ft_part in layer: 
            lora_ft_part /= client_numer

    return layer_lora_ft_part_list

def FedFWSVD(lora, previous_lora, r: int, adaptive_lora_rank:bool, adaptive_lora_threshold:float, logger):
    layer_lora_ft_part_list = aggregate(lora)
    previous_layer_lora_ft_part_list = aggregate(previous_lora)

    result = copy.deepcopy(lora[0])
    total_loss = 0
    layer_lora_ft_part_r_list = []

    for layer_index, layer in enumerate(layer_lora_ft_part_list):
        lora_ft_part_r_list = []
        for lora_ft_part_index, lora_ft_part in enumerate(layer):
            A, B, loss, r = FWSVD(lora_ft_part, previous_layer_lora_ft_part_list[layer_index][lora_ft_part_index], r, adaptive_lora_rank, adaptive_lora_threshold, logger)
            total_loss += loss
            result[layer_index][lora_ft_part_index] = [A, B]
            lora_ft_part_r_list.append(r)
            logger.debug(f"reconstruct loss of {layer_index} {lora_ft_part_index} {loss}")
            
        layer_lora_ft_part_r_list.append(lora_ft_part_r_list)

    logger.debug(f"total average reconstruct loss is {total_loss:.10f}")
    return result, total_loss, layer_lora_ft_part_r_list

def SVD(W, r: int, adaptive:bool, threshold:float, logger):

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    logger.debug(f"singular values: {S.tolist()[:r]} {torch.sum(S[:r].pow(2)) / torch.sum(S.pow(2))}")
    logger.debug(f"singular values: {S.tolist()}")

    if adaptive:
        
        squared_singular_values = S.pow(2)
        squared_singular_values = S
        
        total_squared_sum = torch.sum(squared_singular_values)
        
        cumulative_squared_sum = torch.cumsum(squared_singular_values, dim=0)
        
        threshold = threshold * total_squared_sum
        
        index = torch.where(cumulative_squared_sum >= threshold)[0][0]
        r = index.item() + 1

    B = U[:, :r] @ torch.diag(S[:r])
    A = Vh[:r, :]

    W_approx = torch.mm(B, A)

    loss = torch.norm(W - W_approx) / W.numel()

    return A, B, loss, r

def FedSVD(lora_locals, r: int, adaptive_lora_rank:bool, adaptive_lora_threshold:float, logger):
    """_summary_

    Args:
        lora_locals (list[dict[dcit[list[tensor]]]]): clients, layer_index, lora_ft_part, [lora_A, lora_B]
        r (int): target lora rank if adaptive_lora_rank is False
        adaptive_lora_rank (bool): whether to adaptively determine the lora rank
        adaptive_lora_threshold (float): the threshold of the adaptive lora rank
        logger (_type_): _description_

    Returns:
        lora_avg dict[dcit[list[tensor]]]: layer_index, lora_ft_part, [lora_A, lora_B]
        total_loss float: the total reconstruction loss of the SVD
        layer_lora_ft_part_r_list dict[dict[int]]: layer_index, lora_ft_part, r
        layer_lora_ft_part_w_list dict[dict[tensor]]: layer_index, lora_ft_part, W
    """

    layer_lora_ft_part_w_list = {} 
    
    for layer_index in lora_locals[0]: 
        
        lora_ft_parts = {}
        for lora_ft_part in lora_locals[0][layer_index]: 

            lora_ft_part_shape = torch.Size(
                (
                    lora_locals[0][layer_index][lora_ft_part][1].shape[0], 
                    lora_locals[0][layer_index][lora_ft_part][0].shape[1]
                )
            )
            lora_ft_parts[lora_ft_part] = torch.zeros(
                lora_ft_part_shape, 
                dtype=lora_locals[0][layer_index][lora_ft_part][0].dtype, 
                device=lora_locals[0][layer_index][lora_ft_part][0].device
            )
        layer_lora_ft_part_w_list[layer_index] = lora_ft_parts

    for i in range(len(lora_locals)): 
        for layer_index in lora_locals[i]:
            for lora_ft_part in lora_locals[i][layer_index]:

                layer_lora_ft_part_w_list[layer_index][lora_ft_part] += torch.mm(
                    lora_locals[i][layer_index][lora_ft_part][1], 
                    lora_locals[i][layer_index][lora_ft_part][0]
                )

    client_numer = len(lora_locals)
    for layer_index in layer_lora_ft_part_w_list: 
        for lora_ft_part in layer_lora_ft_part_w_list[layer_index]: 

            layer_lora_ft_part_w_list[layer_index][lora_ft_part] /= client_numer

    global_lora = copy.deepcopy(lora_locals[0])
    total_loss = 0
    layer_lora_ft_part_r_list = {}

    for layer_index in layer_lora_ft_part_w_list:
        lora_ft_part_r_list = {}
        for lora_ft_part in layer_lora_ft_part_w_list[layer_index]:
            A, B, loss, r = SVD(
                layer_lora_ft_part_w_list[layer_index][lora_ft_part], r, 
                adaptive_lora_rank, adaptive_lora_threshold, logger
            )
            total_loss += loss.item()
            global_lora[layer_index][lora_ft_part] = [A, B]
            lora_ft_part_r_list[lora_ft_part] = r
            logger.debug(f"reconstruct loss of {layer_index} {lora_ft_part} {loss}")

        layer_lora_ft_part_r_list[layer_index] = lora_ft_part_r_list

    logger.debug(f"total average reconstruct loss is {total_loss:.10f}")
    
    return global_lora, total_loss, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list

def FedABOptimHandler(W, A, B):
    
    W = W.clone().detach()
    A = A.clone().detach().requires_grad_(True)
    B = B.clone().detach().requires_grad_(True)

    optimizer = optim.Adam([A, B], lr=0.1)
    num_epoch = 100

    for epoch in range(num_epoch):
        loss = torch.norm(W - torch.mm(B, A), p=2) / W.numel()
        
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()
        if epoch == 0:
            print(f'Epoch [{epoch + 1}/{num_epoch}], Loss: {loss.item():.10f}')

    print(f'Final Loss: {loss.item():.10f}')
    return A, B

def FedABOptim(lora):

    layer_weight_list = []
    AB_list = []

    device = lora[0][0][0][0].device
    for layer in lora[0]:
        
        q_shape = torch.Size((layer[0][1].shape[0], layer[0][0].shape[1]))
        q_dtype = layer[0][0].dtype
        v_shape = torch.Size((layer[1][1].shape[0], layer[1][0].shape[1]))
        v_dtype = layer[1][0].dtype
        layer_weight_list.append(
            [
                torch.zeros(q_shape, dtype=q_dtype, device=device),
                torch.zeros(v_shape, dtype=v_dtype, device=device)
            ]
        )
        
        AB_list.append(
            [
                torch.zeros_like(layer[0][0], dtype=layer[0][0].dtype, device=device),
                torch.zeros_like(layer[0][1], dtype=layer[0][1].dtype, device=device),
                torch.zeros_like(layer[1][0], dtype=layer[1][0].dtype, device=device),
                torch.zeros_like(layer[1][1], dtype=layer[1][1].dtype, device=device),
            ]
        )

    for client in lora:
        for layer_index, layer in enumerate(client):
            layer_weight_list[layer_index][0] += torch.mm(
                layer[0][1], layer[0][0])
            layer_weight_list[layer_index][1] += torch.mm(
                layer[1][1], layer[1][0])

            AB_list[layer_index][0] += layer[0][0]
            AB_list[layer_index][1] += layer[0][1]
            AB_list[layer_index][2] += layer[1][0]
            AB_list[layer_index][3] += layer[1][1]

    for layer_weight in layer_weight_list:
        layer_weight[0] /= len(lora)
        layer_weight[1] /= len(lora)

    for layer in AB_list:
        for i in range(len(layer)):
            layer[i] /= len(lora)

    result = copy.deepcopy(lora[0])
    for layer_index, layer_weight in enumerate(layer_weight_list):
        q_a, q_b, v_a, v_b = AB_list[layer_index]
        q_a, q_b = FedABOptimHandler(layer_weight[0], q_a, q_b)
        v_a, v_b = FedABOptimHandler(layer_weight[1], v_a, v_b)

        result[layer_index][0] = (q_a, q_b)
        result[layer_index][1] = (v_a, v_b)

    return result

def efficient_gram_schmidt(matrix):
    Q, _ = torch.linalg.qr(matrix, mode='reduced')
    return Q

def get_delta_w_res(A_list, B_list, A_global, B_global):
    term1 = torch.mean(torch.stack([b @ a for b, a in zip(B_list, A_list)]), dim=0)
    term2 = B_global @ A_global
    Delta_W_res = term1 - term2
    
    return Delta_W_res

def decompose_delta_w_res_via_gram_schmidt(Delta_W_res, B_stack):
    U = efficient_gram_schmidt(B_stack)
    V = U.T @ Delta_W_res
    return U, V

def FedexLora(lora_locals, logger):
    """_summary_

    Args:
        lora_locals (list[dict[dcit[list[tensor]]]]): clients, layer_index, lora_ft_part, [lora_A, lora_B]
        logger (_type_): _description_

    Returns:
        lora_avg dict[dcit[list[tensor]]]: layer_index, lora_ft_part, [lora_A, lora_B]
        layer_lora_ft_part_r_list dict[dict[int]]: layer_index, lora_ft_part, r
        layer_lora_ft_part_w_list dict[dict[tensor]]: layer_index, lora_ft_part, W
    """
    
    lora_avg = copy.deepcopy(lora_locals[0])

    for i in range(1, len(lora_locals)):   
        for layer_index in lora_locals[i]:
            for lora_ft_part in lora_locals[i][layer_index]:
                length = len(lora_locals[i][layer_index][lora_ft_part])
                for index in range(length):
                    lora_avg[layer_index][lora_ft_part][index] = torch.add(
                        lora_avg[layer_index][lora_ft_part][index], 
                        lora_locals[i][layer_index][lora_ft_part][index]
                    )

    delta_w_res_u_v_list = {}
    for layer_index in lora_avg:
        delta_w_res_u_v_list[layer_index] = {}
        for lora_ft_part in lora_avg[layer_index]:
            delta_w_res_u_v_list[layer_index][lora_ft_part] = []
            length = len(lora_avg[layer_index][lora_ft_part])
            for index in range(length):
                lora_avg[layer_index][lora_ft_part][index] = torch.div(
                    lora_avg[layer_index][lora_ft_part][index],
                    len(lora_locals)
                )
            
            clients_A = [lora_locals[i][layer_index][lora_ft_part][0] for i in range(len(lora_locals))]
            clients_B = [lora_locals[i][layer_index][lora_ft_part][1] for i in range(len(lora_locals))]
            global_A = lora_avg[layer_index][lora_ft_part][0]
            global_B = lora_avg[layer_index][lora_ft_part][1]

            Delta_W_res = get_delta_w_res(
                clients_A, clients_B,
                global_A, global_B,
            )
            if layer_index == 0 and lora_ft_part == 'attention.self.query':
                logger.info(f"delta W res: {Delta_W_res.sum()}")

            B_stack_list = clients_B + [global_B]
            B_stack = torch.cat(B_stack_list, dim=1)
            U, V = decompose_delta_w_res_via_gram_schmidt(Delta_W_res, B_stack)

            Delta_W_rec = U @ V
            delta_w_res_u_v_list[layer_index][lora_ft_part] = [U, V]
            Delta_W_rec = U @ V
            reconstruction_error = torch.norm(Delta_W_res - Delta_W_rec)
            logger.debug(f"\n重构误差 (L2 Norm): {reconstruction_error.item():.10f}")
    
    layer_lora_ft_part_w_list = {} 
    layer_lora_ft_part_r_list = {} 
    for layer in lora_avg:
        lora_ft_parts_w = {}
        lora_ft_parts_r = {}
        for lora_ft_part in lora_avg[layer]:
            lora_ft_parts_w[lora_ft_part] = lora_avg[layer][lora_ft_part][1] @ lora_avg[layer][lora_ft_part][0]
            lora_ft_parts_r[lora_ft_part] = lora_avg[layer][lora_ft_part][0].shape[0]
        layer_lora_ft_part_w_list[layer] = lora_ft_parts_w
        layer_lora_ft_part_r_list[layer] = lora_ft_parts_r
    
    return lora_avg, delta_w_res_u_v_list, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list
